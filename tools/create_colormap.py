import numpy as np
import matplotlib.pyplot as plt
import argparse

def main():
    parser = argparse.ArgumentParser("Colormap generator")

    parser.add_argument("--colormap", type=str, required=True, help="Matplotlib colormap to generate")
    parser.add_argument("--output", type=str, required=True, help="Output colormap file")
    parser.add_argument("--size", type=int, default=256, help="Output colormap file")

    args = parser.parse_args()

    size = args.size

    # Fetch the colormap with the requested number of levels (lut)
    cmap = plt.get_cmap(args.colormap, lut=size)

    # Sample the colormap and scale to standard 8-bit color values (0-255)
    data = (cmap(np.linspace(0, 1, size)) * 255).astype(np.uint8)

    # Flatten and write the raw bytes to the output file

    data.reshape(-1).tofile(args.output)

if __name__ == "__main__":
    main()
