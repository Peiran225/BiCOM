"""Frozen encoder features and missing-modality readouts for two or three modalities."""

import numpy as np
import torch
from experiment_runtime import SplitMetricAccumulator
from tasks.cremad_baselines import baseline_features, _modality_logits_for_eval, mla_fuse

NATIVE = {"multiloss", "mimo", "mmpareto", "mlgm", "mla"}


def extract_features(model, loader, device):
    """Extract frozen features in loader order; no encoder or head is trained."""
    model.eval()
    values = {m: [] for m in model.modality_names}
    targets, sample_ids = [], []
    with torch.no_grad():
        for batch in loader:
            targets.extend(batch.labels.tolist())
            sample_ids.extend(batch.sample_ids)
            encoded = baseline_features(model, batch.to(device))
            for m in values:
                values[m].append(encoded[m].cpu().numpy())
    return dict(targets=np.asarray(targets), sample_ids=np.asarray(sample_ids),
                **{m: np.concatenate(v) for m, v in values.items()})


def training_means(features, modalities, device):
    """Missing-feature means are computed from the training split only."""
    means = {}
    for m in modalities:
        values = features[m]
        total = np.zeros(values.shape[1], dtype=np.float64)
        for i in range(0, len(values), 32):
            total += values[i:i + 32].astype(np.float64).sum(0)
        means[m] = torch.from_numpy((total / len(values)).astype(np.float32)).unsqueeze(0).to(device)
    return means


def fit_linear_probe(train_x, train_y, val_x, val_y, labels, *,
                     candidates=(.01, .1, 1., 10.), max_iter=50000,
                     maxfun=1000000, tol=1e-4):
    """Return the Val-selected classifier and all scores; Test is never an input.

    The experiment environment uses sklearn 1.1.3. Its logistic solver omits
    SciPy's maxfun option, so supply that budget during these sequential fits.
    """
    from types import SimpleNamespace
    from unittest.mock import patch
    import warnings
    from scipy.optimize import minimize
    from sklearn.linear_model import LogisticRegression, _logistic
    from sklearn.metrics import f1_score
    from sklearn.exceptions import ConvergenceWarning

    if not candidates:
        raise ValueError("At least one regularization candidate is required")
    results, models = [], []
    diagnostics = []

    def minimize_probe(*args, **kwargs):
        kwargs["options"] = dict(kwargs["options"], maxfun=maxfun)
        result = minimize(*args, **kwargs)
        diagnostics.append(result)
        return result

    train_x = np.asarray(train_x, dtype=np.float64, order="C")
    val_x = np.asarray(val_x, dtype=np.float64, order="C")
    with warnings.catch_warnings(), patch.object(_logistic, "optimize", SimpleNamespace(minimize=minimize_probe)):
        warnings.simplefilter("error", ConvergenceWarning)
        for c in candidates:
            model = LogisticRegression(C=c, solver="lbfgs", penalty="l2", multi_class="multinomial",
                                       max_iter=max_iter, tol=tol, random_state=0, n_jobs=1)
            model.fit(train_x, train_y)
            result = diagnostics[-1]
            if not result.success:
                raise RuntimeError("Linear probe did not converge: " + str(result.message))
            score = f1_score(val_y, model.predict(val_x), labels=labels, average="macro", zero_division=0)
            results.append(dict(C=c, validation_macro_f1=float(score), iterations=int(model.n_iter_.max()),
                                function_evaluations=int(result.nfev)))
            models.append(model)
    best = max(range(len(results)), key=lambda i: (results[i]["validation_macro_f1"], -results[i]["C"]))
    return models[best], results

def missing_assignment(n,modalities):
    rng=np.random.RandomState(0)
    selected=rng.choice(n,size=n//2,replace=False)
    return selected,rng.randint(0,len(modalities),size=len(selected))

def metric(y,p,labels,split):
    meter=SplitMetricAccumulator(labels,split);meter.update(y,predictions=p)
    return meter.compute().to_dict()

def head_predictions(model,aux,method,data,means,mods,device):
    if hasattr(model, "eval"):
        model.eval()
    if aux is not None:
        aux.eval()
    def fuse(z):return mla_fuse(_modality_logits_for_eval(model,aux,z)) if method=='mla' else model.fuse_encoded(z)
    n=len(data['targets']);outputs={k:[] for k in ['fused']+['a_'+m for m in mods]+(['b_'+m for m in mods] if method in NATIVE else [])+['missing50']}
    indices,removed=missing_assignment(n,mods);assignment=np.full(n,-1,dtype=np.int64);assignment[indices]=removed
    with torch.no_grad():
        for start in range(0,n,32):
            z={m:torch.from_numpy(data[m][start:start+32]).to(device) for m in mods}
            outputs['fused'].extend(fuse(z).argmax(1).cpu().tolist())
            replacements={m:(model.mask_tokens[m].unsqueeze(0) if method in ('bilevel','dropout') else means[m]).expand_as(z[m]) for m in mods}
            for m in mods:
                zz={k:z[k] if k==m else replacements[k] for k in mods}
                outputs['a_'+m].extend(fuse(zz).argmax(1).cpu().tolist())
            if method in NATIVE:
                native=_modality_logits_for_eval(model,aux,z)
                for m in mods:outputs['b_'+m].extend(native[m].argmax(1).cpu().tolist())
            pattern=torch.from_numpy(assignment[start:start+32]).to(device)
            zz={m:torch.where((pattern==i).unsqueeze(1),replacements[m],z[m]) for i,m in enumerate(mods)}
            outputs['missing50'].extend(fuse(zz).argmax(1).cpu().tolist())
    return {k:np.asarray(v) for k,v in outputs.items()}
