import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

def make_variants(img):
    f = img.astype(np.float32)

    dark          = f * 0.3                      # pull values toward 0
    bright        = 255 - (255 - f) * 0.3        # push values toward 255
    low_contrast  = 128 + (f - 128) * 0.25       # squeeze around mid-gray
    high_contrast = 128 + (f - 128) * 2.0        # spread away from mid-gray

    def to_uint8(x):
        return np.clip(x, 0, 255).astype(np.uint8)

    return {
        "Dark image":          to_uint8(dark),
        "Bright image":        to_uint8(bright),
        "Low contrast image":  to_uint8(low_contrast),
        "High contrast image": to_uint8(high_contrast),
    }


def show_analysis(variants):
    n = len(variants)
    fig, axes = plt.subplots(n, 3, figsize=(15, 3.6 * n))

    for row, (name, img) in enumerate(variants.items()):
        hist = compute_histogram(img)
        cdf = compute_cdf(hist)

        axes[row, 0].imshow(img, cmap="gray", vmin=0, vmax=255)
        axes[row, 0].set_title(name)
        axes[row, 0].axis("off")

        axes[row, 1].bar(np.arange(256), hist, width=1.0, color="gray")
        axes[row, 1].set_title(f"Histogram - {name}")
        axes[row, 1].set_xlim(0, 255)

        axes[row, 2].plot(np.arange(256), cdf, color="crimson")
        axes[row, 2].set_title(f"CDF - {name}")
        axes[row, 2].set_xlim(0, 255)
        axes[row, 2].set_ylim(0, 1.05)
        axes[row, 2].grid(alpha=0.3)

    plt.tight_layout()
    plt.show()


def load_grayscale(path):
    """Load an image and convert it to an 8-bit grayscale NumPy array."""
    return np.array(Image.open(path).convert("L"))


def compute_histogram(img, levels=256):
    """Count how many pixels have each intensity value (0..levels-1)."""
    hist = np.zeros(levels, dtype=np.int64)
    for value in img.ravel():
        hist[value] += 1
    return hist
    # Equivalent, and much faster:
    # return np.bincount(img.ravel(), minlength=levels)


def compute_cdf(hist):
    """Cumulative distribution function, normalized to the range [0, 1]."""
    cdf = np.cumsum(hist)
    return cdf / cdf[-1]


def show_results(img, hist, cdf):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].imshow(img, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title("Grayscale Image")
    axes[0].axis("off")

    axes[1].bar(np.arange(256), hist, width=1.0, color="gray")
    axes[1].set_title("Histogram")
    axes[1].set_xlabel("Intensity")
    axes[1].set_ylabel("Pixel count")
    axes[1].set_xlim(0, 255)

    axes[2].plot(np.arange(256), cdf, color="crimson")
    axes[2].set_title("CDF")
    axes[2].set_xlabel("Intensity")
    axes[2].set_ylabel("Cumulative probability")
    axes[2].set_xlim(0, 255)
    axes[2].set_ylim(0, 1.05)
    axes[2].grid(alpha=0.3)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    IMAGE_PATH = "/content/demo.png"   # or the Colab upload path

    original = load_grayscale(IMAGE_PATH)

    variants = {"Original image": original}
    variants.update(make_variants(original))

    for name, im in variants.items():
        print(f"{name:22s} mean={im.mean():6.1f}  std={im.std():6.1f}  "
              f"min={im.min():3d}  max={im.max():3d}")

    show_analysis(variants)
