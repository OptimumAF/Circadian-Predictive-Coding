"""Bounded combined-tree software cohort; named API costs, no hidden study."""
import json
import math
import os
from pathlib import Path
import sys
import threading
import time
from functools import wraps

os.environ["PYTEST_DISABLE_PLUGIN_AUTOLOAD"]="1"
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[key]="1"
sys.path.insert(0,str(Path.cwd()))
stage=Path(__file__).resolve().parent
name=sys.argv[1]
assert name in ("windows-1","windows-2","windows-3","windows-4","linux-1","linux-2")
(stage/(name+".attempted")).open("x").write("One bounded correctness cohort.\n")
started=time.monotonic()
caps=dict(init=0,draws=0,initial_values=0,optimizers=0,sgd=0,backward=0,autograd=0,
          native_train=0,native_predict=0,forward=0,forward_rows=0,lapack=0,lapack_rows=0,
          real_feature=0,real_feature_rows=0,real_fit=0,real_fit_rows=0,
          real_predict=0,real_predict_rows=0,script_feature=500,script_feature_rows=5000,
          script_fit=200,script_fit_rows=2000,script_predict=500,script_predict_rows=5000,
          snapshots=20000,clones=0,clone_scalars=0,environments=0,bundle_reads=0,
          script_environments=100,script_steps=1600,script_init=100)
previous={k:0 for k in caps}
for path in stage.glob(name.split("-")[0]+"-*-work.json"):
    if path.name == name+"-work.json":
        raise RuntimeError("cohort already spent")
    import json as saved_json
    for key,value in saved_json.loads(path.read_text())["counts"].items():
        previous[key]+=value
counts={k:0 for k in caps}
returned=counts.copy()
outcomes=[]
def wrap(original,key,extra=None):
    @wraps(original)
    def call(*args,**kwargs):
        costs={key:1,**({} if extra is None else extra(args,kwargs))}
        for k,v in costs.items():
            counts[k]+=v
        if any(counts[k]+previous[k]>caps[k] for k in caps):
            raise RuntimeError("original software work cap spent")
        result=original(*args,**kwargs)
        for k,v in costs.items():
            returned[k]+=v
        return result
    return call

from src.shared.process_memory import ProcessRssSampler
done=threading.Event()
error,exit_code=None,1
with ProcessRssSampler(interval_seconds=.01) as memory:
    def watch():
        while not done.wait(.02):
            if time.monotonic()-started>120 or (memory.peak_bytes or 0)>512*1024**2:
                (stage/(name+"-timeout.json")).write_text(json.dumps(counts))
                os._exit(2)
    threading.Thread(target=watch,daemon=True).start()
    try:
        import pytest
        import torch
        import numpy as np
        from src.adapters import torch_recurrent_learner as native
        from src.adapters import minigrid_recurrent_readout as owner
        from src.adapters import minigrid_policy_evaluation as evaluation
        from scripts import recurrent_readout_example as example

        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        native.TorchRecurrentLearner.__init__=wrap(native.TorchRecurrentLearner.__init__,"init")
        native.TorchRecurrentLearner.train_batch=wrap(native.TorchRecurrentLearner.train_batch,"native_train")
        native.TorchRecurrentLearner.predict=wrap(native.TorchRecurrentLearner.predict,"native_predict")
        native._optimizer=wrap(native._optimizer,"optimizers")
        native._forward=wrap(native._forward,"forward",lambda a,k:dict(forward_rows=len(a[1])))
        torch.Tensor.backward=wrap(torch.Tensor.backward,"backward")
        torch.autograd.grad=wrap(torch.autograd.grad,"autograd")
        torch.optim.SGD.step=wrap(torch.optim.SGD.step,"sgd")
        torch.Tensor.clone=wrap(torch.Tensor.clone,"clones",lambda a,k:dict(clone_scalars=a[0].numel()))
        np.linalg.lstsq=wrap(np.linalg.lstsq,"lapack",lambda a,k:dict(lapack_rows=len(a[0])))
        evaluation.MiniGridKeyDoor.__init__=wrap(evaluation.MiniGridKeyDoor.__init__,"environments")
        example._episodes=wrap(example._episodes,"bundle_reads")
        original_randn=torch.randn
        def randn(*a,**k):
            if k.get("generator") is None:
                raise RuntimeError("global random draw forbidden")
            return original_randn(*a,**k)
        def draw_cost(a,k):
            shape=k.get("size",a)
            if len(shape)==1 and isinstance(shape[0],(tuple,list)):
                shape=shape[0]
            return dict(initial_values=math.prod(shape))
        torch.randn=wrap(randn,"draws",draw_cost)
        real_ports=(owner.read_native_activations,owner.fit_categorical_linear,owner.predict_categorical_linear)
        real_environment=evaluation.MiniGridKeyDoor
        real_native_class=native.TorchRecurrentLearner
        class Receipts:
            @pytest.hookimpl(hookwrapper=True)
            def pytest_runtest_call(self,item):
                saved=[]
                if native.TorchRecurrentLearner is not real_native_class:
                    current=native.TorchRecurrentLearner
                    original=current.__init__
                    current.__init__=wrap(original,"script_init")
                    saved.append((current,"__init__",original))
                for attr,kind,index,real in zip(
                    ("read_native_activations","fit_categorical_linear","predict_categorical_linear"),
                    ("feature","fit","predict"),(1,0,1),real_ports,strict=True):
                    original=getattr(owner,attr)
                    key=("real_" if original is real else "script_")+kind
                    setattr(owner,attr,wrap(original,key,lambda a,k,key=key,index=index:{key+"_rows":len(a[index])}))
                    saved.append((owner,attr,original))
                original=native._snapshot
                native._snapshot=wrap(original,"snapshots")
                saved.append((native,"_snapshot",original))
                if evaluation.MiniGridKeyDoor is not real_environment:
                    for attr,key in (("__init__","script_environments"),("step","script_steps")):
                        original=getattr(evaluation.MiniGridKeyDoor,attr)
                        setattr(evaluation.MiniGridKeyDoor,attr,wrap(original,key))
                        saved.append((evaluation.MiniGridKeyDoor,attr,original))
                try:
                    yield
                finally:
                    for obj,attr,original in reversed(saved):
                        setattr(obj,attr,original)
            def pytest_collection_finish(self,session):
                if len(session.items)>38:
                    raise RuntimeError("original distinct case cap spent")
            def pytest_runtest_logreport(self,report):
                if report.when=="call" or report.failed:
                    outcomes.append(dict(nodeid=report.nodeid,when=report.when,outcome=report.outcome))
        (stage/"cache").mkdir(exist_ok=True)
        nodes=sys.argv[2:] or ["tests/test_recurrent_readout_sequential.py"]
        exit_code=int(pytest.main(["-q","-s","-o","addopts=","-p","no:cacheprovider",
                                  "--basetemp",str(stage/"cache"/name),*nodes],plugins=[Receipts()]))
    except BaseException as exc:
        error=f"{type(exc).__name__}: {exc}"
    finally:
        done.set()
record=dict(exit=exit_code,error=error,seconds=time.monotonic()-started,peak_bytes=memory.peak_bytes,
            counts=counts,returned=returned,caps=caps,previous=previous,outcomes=outcomes)
record["budget_ok"]=(record["seconds"]<=120 and 0<(memory.peak_bytes or 0)<=512*1024**2
                     and all(counts[k]+previous[k]<=caps[k] for k in caps))
(stage/(name+"-work.json")).open("x").write(json.dumps(record,indent=2)+"\n")
print(json.dumps({k:record[k] for k in ("exit","error","seconds","peak_bytes","counts","returned","budget_ok")}))
raise SystemExit(exit_code if record["budget_ok"] else 2)

