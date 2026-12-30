import torch

def quaternion_to_matrix(q):
    if q.shape[-1] != 4:
        raise ValueError("Expected real-first quaternion")
    r, i, j, k = torch.unbind(q, -1)
    two_s = 2.0 / (q * q).sum(-1)
    return torch.stack((
        1-two_s*(j*j+k*k), two_s*(i*j-k*r), two_s*(i*k+j*r),
        two_s*(i*j+k*r), 1-two_s*(i*i+k*k), two_s*(j*k-i*r),
        two_s*(i*k-j*r), two_s*(j*k+i*r), 1-two_s*(i*i+j*j)
    ), -1).reshape(q.shape[:-1]+(3,3))
