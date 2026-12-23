# Cell 1
import torch

def cross_entropy(logits, targets):
    # TODO: numerically stable mean cross-entropy
    z = torch.tensor(logits, dtype=torch.float32)
    # z = torch.as_tensor(logits, dtype=torch.float32)
    print(z.dtype)
    z_max = z.max(dim=-1, keepdim=True).values
    targets = torch.as_tensor(targets, dtype=torch.long)
    z = z - z_max

    # - log ( e^x_t - M  / sum e^x_i - M)
    # log (sum e^x_i - M) - ( x_t - M)
    r1 = torch.log(torch.exp(z).sum(dim=-1, keepdim=True))
    print(r1.shape)
    r2 = z.gather(dim=-1, index=targets.unsqueeze(-1))
    ans = r1 - r2
    return ans.mean()
    
# import torch
# 
# def cross_entropy(logits, targets):
    # z = torch.as_tensor(logits, dtype=torch.float32)
    # targets = torch.as_tensor(targets, dtype=torch.long)
# 
    # z = z - z.amax(dim=-1, keepdim=True)
# 
    # r1 = torch.log(torch.exp(z).sum(dim=-1, keepdim=True))
    # r2 = z.gather(dim=-1, index=targets.unsqueeze(-1))
# 
    # return (r1 - r2).mean()