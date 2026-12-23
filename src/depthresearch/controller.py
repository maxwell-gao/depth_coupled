"""Small function-space trust region over layer update directions."""
import torch
from torch.nn import functional as F
from .model import layer_groups, nll


def probe_quadratic(model, x, y, directions, step=1e-3):
    """Compute directional finite differences for each parameter group.

    Directions use the base optimizer's parameter units. This is expensive.
    The probe is a local quadratic model, not a full Hessian.
    """
    groups = layer_groups(model)
    if len(groups) != len(directions): raise ValueError('Wrong direction count.')
    model.eval()
    with torch.no_grad():
        z = model(x).float().detach()
    u=[]
    for group, dg in zip(groups,directions):
        if len(group)!=len(dg): raise ValueError('Wrong direction shape.')
        with torch.no_grad():
            for p,d in zip(group,dg): p.add_(d,alpha=step)
            zp = model(x).float().detach()
            for p,d in zip(group,dg): p.add_(d,alpha=-step)
        u.append(((zp-z)/step).reshape(-1,z.shape[-1]))
    U=torch.stack(u,1)
    p=z.softmax(-1).reshape(-1,z.shape[-1])
    target=y.reshape(-1)
    grad=p.clone()
    grad[torch.arange(len(target),device=target.device),target]-=1
    b=-(U*grad[:,None,:]).sum((0,2))/len(target)
    mu=(U*p[:,None,:]).sum(-1)
    centered=U-mu[...,None]
    G=torch.einsum('niv,njv,nv->ij',centered,centered,p)/len(target)
    return b.double().cpu(),G.double().cpu()


def allocate(b,G,regularizer=0.3,minimum=0.5,maximum=1.5):
    """Solve a damped local quadratic with nonnegative bounded scales."""
    n=len(b)
    mat=G+regularizer*torch.eye(n,dtype=torch.float64)
    rhs=b+regularizer*torch.ones(n,dtype=torch.float64)
    try: alpha=torch.linalg.solve(mat,rhs)
    except RuntimeError: alpha=torch.ones(n,dtype=torch.float64)
    alpha=alpha.clamp(minimum,maximum)
    # Control total nominal update size.
    alpha=(alpha/alpha.mean()).clamp(minimum,maximum)
    return alpha.tolist()
