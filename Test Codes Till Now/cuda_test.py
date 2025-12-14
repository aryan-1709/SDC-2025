import torch

def check_cuda():
    if torch.cuda.is_available():
        print(f"CUDA is available! {torch.cuda.device_count()} device(s) detected.")
        print(f"Current CUDA device: {torch.cuda.current_device()}")
        print(f"Device name: {torch.cuda.get_device_name(torch.cuda.current_device())}")
    else:
        print("CUDA is not available on this system.")

if __name__ == "__main__":
    check_cuda()
