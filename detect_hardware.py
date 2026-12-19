import torch

MIN_FREE_VRAM = 6.0

def select_device():
    try:
        if torch.cuda.is_available():
            free_memory, total_memory = torch.cuda.mem_get_info()
            free_vram = free_memory / (1024 ** 3)

            if free_vram >= MIN_FREE_VRAM:
                return "GPU"

    except Exception:
        pass

    return "CPU"


if __name__ == "__main__":
    print(select_device())