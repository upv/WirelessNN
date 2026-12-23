"""Bounded CPU/GPU probes using the repository simulator.

Checks that the uplink chain gives the same link-level numbers on another device or
software stack. It separates the random part (drawn once, on the CPU) from the
deterministic receiver part (re-run on the device under test):

    make   small CPU fixture: for 1 UE x rank 1, 1 x 2 and 2 x 2 at SNR -10, -5,
           10 dB, the bits b [B, UE, Nb], channel h [B, 1, RX, UE, A, T, Nfft] and
           received grid y [B, 1, RX, T, Nfft] of 8 slots (8 RX, 4 PRB, FFT 64),
           written to $COMPAT_DATA_DIR/fixture.npz + fixture.json (config, N0)
    run    on --device: channel estimation (perfect, ls_lin), L-MMSE detection and
           LDPC decoding of every fixture slot; bit / block error counts and
           NMSE = Σ|ĥ − h|² / Σ|h|² (float64 sums) per case, plus a precision
           probe (one DenoiseNN training step in float32 / float16 / bfloat16)
           and a checkpoint round trip between devices -> JSON
    ddp    two-process gloo DistributedDataParallel step on a small DenoiseNN

run_v100_check.py compares the "run" JSON of the GPU with that of the CPU.
"""
import argparse
import os
import sys
from dataclasses import asdict
import hashlib
import importlib.metadata as md
import json
from pathlib import Path
import platform
import tempfile

import numpy as np
import torch

REPOSITORY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY))
ROOT = Path(os.environ.get("COMPAT_DATA_DIR", str(REPOSITORY / "runs" / "compatibility"))).resolve()


def save(path, data):
    """Strict JSON (NaN / inf raise) so a result file stays portable."""
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')


def identity():
    """Architecture, Python, package versions, CUDA and GPU of this host."""
    return dict(architecture=platform.machine(), python=platform.python_version(),
                packages={p: md.version(p) for p in ('torch','sionna','numpy','scipy')},
                cuda_runtime=torch.version.cuda, cuda_available=torch.cuda.is_available(),
                gpu_count=torch.cuda.device_count(),
                gpu_name=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                capability=list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else None,
                nccl=torch.distributed.is_nccl_available(), gloo=torch.distributed.is_gloo_available())


def make_fixture():
    """Draw the random part of the chain once on the CPU: b, h and y per case."""
    from nr_ul_sim import NRUplinkSimulator, SimConfig
    ROOT.mkdir(parents=True, exist_ok=True)
    arrays, rows = {}, []
    for users, layers in ((1,1),(1,2),(2,2)):
        cfg = SimConfig(num_ue=users, num_layers=layers, num_rx_ant=8, num_prb=4,
                        fft_size=64, num_interferers=0, receivers=('lmmse',),
                        channel_estimators=('perfect','ls_lin'), seed=713+users*10+layers)
        sim = NRUplinkSimulator(cfg)
        assert sim.device.type == 'cpu'
        for snr in (-10., -5., 10.):
            slot = sim.generate_slot(8,snr,0.)
            key=f'u{users}l{layers}_snr{snr:g}'
            for field in ('b','h','y'):
                arrays[f'{key}_{field}']=slot[field].detach().cpu().numpy()
            rows.append(dict(key=key, config=asdict(cfg), snr_db=snr, no=float(slot['no'])))
    np.savez_compressed(ROOT/'fixture.npz', **arrays)
    save(ROOT/'fixture.json', rows)
    print('Fixture:', len(rows), 'cases; bytes:', (ROOT/'fixture.npz').stat().st_size)


@torch.no_grad()
def metrics(device):
    """Deterministic receiver part on ``device`` for every fixture case.

    The stored y and h replace generate_slot(), so only estimation, equalisation,
    demapping and decoding run here. Returns one row per (case, estimator) with
    the ErrorStats counters and the NMSE against the true effective channel.
    """
    from nr_ul_sim import NRUplinkSimulator, SimConfig
    from nr_ul_sim.metrics import ErrorStats
    rows=json.loads((ROOT/'fixture.json').read_text())
    results=[]
    with np.load(ROOT/'fixture.npz',allow_pickle=False) as data:
        for row in rows:
            sim=NRUplinkSimulator(SimConfig(**row['config']))
            assert sim.device.type==device, (sim.device,device)
            slot={k:torch.as_tensor(data[f'{row["key"]}_{k}'].copy(),device=sim.device) for k in ('b','h','y')}
            slot.update(no=row['no'],iot_db=0.,h_int=None)
            sim.estimate_csi(slot)
            htrue=sim.true_channel(slot['h'])
            for estimator in ('perfect','ls_lin'):
                decoded=sim.detect(slot,'lmmse',estimator)
                stat=ErrorStats();stat.update(slot['b'].cpu().numpy(),decoded.cpu().numpy())
                hhat=slot['csi'][estimator][0]
                numerator=float((hhat-htrue).abs().double().square().sum())
                denominator=float(htrue.abs().double().square().sum())
                nmse=numerator/denominator
                results.append(dict(case=row['key'],estimator=estimator,**stat.as_dict(),
                                    squared_error=numerator,target_power=denominator,nmse=nmse,
                                    nmse_db=10*np.log10(nmse) if nmse>0 else None))
    return results


def precision_and_checkpoint(device):
    """One Adam step of the shipped DenoiseNN per dtype, then a checkpoint round trip.

    float16 runs under autocast with a GradScaler and may retry up to 8 times
    while the scaler backs off from overflowing gradients; bfloat16 is skipped
    when the GPU has no native support; the CPU tests float32 only. The
    checkpoint part saves the model, loads it on the CPU, restores it on
    ``device`` and checks the parameters are bit-identical.
    """
    from nr_ul_sim.paper_ce import DenoiseNN
    checkpoint=torch.load(REPOSITORY/'models/paper_ce/denoise_nn.pt',map_location='cpu',weights_only=True)
    rng=np.random.default_rng(42)
    x=torch.tensor(rng.standard_normal((2,2,2,16)),dtype=torch.float32,device=device)
    target=torch.tensor(rng.standard_normal((2,2,2,16)),dtype=torch.float32,device=device)
    results={}
    for dtype in (torch.float32,torch.float16,torch.bfloat16):
        if device=='cpu' and dtype!=torch.float32:
            continue
        if dtype==torch.bfloat16 and not torch.cuda.is_bf16_supported(including_emulation=False):
            results[str(dtype)]={'supported':False}
            continue
        model=DenoiseNN(**checkpoint['config']).to(device)
        model.load_state_dict(checkpoint['state_dict'])
        optim=torch.optim.Adam(model.parameters(),lr=1e-4)
        scaler=torch.amp.GradScaler(device,enabled=(dtype==torch.float16))
        attempts=[]
        successful=False
        for attempt in range(8):
            optim.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device,dtype=dtype,enabled=(dtype!=torch.float32)):
                pred=model(x)
                loss=(pred.float()-target).square().mean()
            scale=float(scaler.get_scale())
            scaler.scale(loss).backward()
            scaler.unscale_(optim)
            finite=all(torch.isfinite(p.grad).all().item() for p in model.parameters() if p.grad is not None)
            loss_finite=bool(torch.isfinite(loss).item())
            attempts.append(dict(scale=scale,loss=float(loss.detach()) if loss_finite else None,finite_gradients=finite))
            print('Precision probe:',device,str(dtype),attempts[-1],flush=True)
            if loss_finite and (finite or dtype==torch.float16):
                scaler.step(optim);scaler.update()
            if finite and loss_finite:
                successful=all(torch.isfinite(p).all().item() for p in model.parameters())
                break
            if dtype!=torch.float16 or not loss_finite:
                break
        results[str(dtype)]={'supported':True,'successful_step':successful,'attempts':attempts}
    # Exercise GPU/CPU mapping on the real project model, without altering its loader.
    with tempfile.TemporaryDirectory(prefix='wirelessnn-checkpoint-') as tmp:
        path=Path(tmp)/'model.pt'
        torch.save({'config':model.config,'state_dict':model.state_dict()},path)
        loaded=torch.load(path,map_location='cpu',weights_only=True)
        assert all(t.device.type=='cpu' for t in loaded['state_dict'].values())
        restored=DenoiseNN(**loaded['config']).to(device)
        restored.load_state_dict(loaded['state_dict'])
        assert all(torch.equal(v.cpu(),restored.state_dict()[k].cpu()) for k,v in model.state_dict().items())
        torch.save({'state_dict':loaded['state_dict']},path)
        back=torch.load(path,map_location=device,weights_only=True)
        assert all(v.device.type==device for v in back['state_dict'].values())
        results['checkpoint']={'source_device':device,'cpu_load':True,'target_reload':True,'exact_parameters':True}
    return results


def ddp_worker(rank,world,path,output):
    """One DDP SGD step per process on different inputs; all ranks must end with
    the same parameters (gradients are all-reduced), and rank 0 checks that the
    unwrapped module's state dict loads into a plain DenoiseNN and back."""
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel
    from nr_ul_sim.paper_ce import DenoiseNN
    torch.set_num_threads(2)
    dist.init_process_group('gloo',init_method='file://'+path,rank=rank,world_size=world)
    try:
        torch.manual_seed(7)
        net=DenoiseNN(channels=8,depth=1,mix_ch=4)
        ddp=DistributedDataParallel(net)
        opt=torch.optim.SGD(ddp.parameters(),lr=.01)
        torch.manual_seed(100+rank)
        x=torch.randn(2,2,2,8)
        loss=ddp(x).square().mean()
        loss.backward();opt.step()
        values=torch.cat([p.detach().reshape(-1) for p in ddp.parameters()])
        gathered=[torch.empty_like(values) for _ in range(world)]
        dist.all_gather(gathered,values)
        assert all(torch.allclose(values,v,atol=1e-7,rtol=1e-6) for v in gathered)
        if rank==0:
            restored=DenoiseNN(channels=8,depth=1,mix_ch=4)
            restored.load_state_dict(ddp.module.state_dict())
            assert not any(k.startswith('module.') for k in ddp.module.state_dict())
            ddp.module.load_state_dict(restored.state_dict())
            save(output,dict(backend='gloo',world_size=world,model='DenoiseNN',finite_loss=bool(torch.isfinite(loss)),
                             synchronized_parameters=True,unwrapped_ddp_to_single_and_back=True,
                             scope='Probe wrapper only; production training scripts do not implement DDP'))
    finally:
        dist.destroy_process_group()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['make','run','ddp'])
    parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    parser.add_argument('--output',default='probe.json')
    args=parser.parse_args()
    torch.set_num_threads(2)
    if args.stage=='make':
        make_fixture()
    elif args.stage=='run':
        result=dict(environment=identity(),device=args.device,
                    fixture_sha256=hashlib.sha256((ROOT/'fixture.npz').read_bytes()).hexdigest(),
                    metrics=metrics(args.device),precision=precision_and_checkpoint(args.device))
        save(args.output,result)
        print('Saved',args.output,'metric rows:',len(result['metrics']))
    else:
        with tempfile.TemporaryDirectory(prefix='wirelessnn-gloo-') as tmp:
            torch.multiprocessing.spawn(ddp_worker,args=(2,str(Path(tmp)/'init'),str(Path(args.output).resolve())),nprocs=2,join=True)
        print('Gloo two-process project-model probe passed')


if __name__=='__main__':
    main()
