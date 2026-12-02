
import numpy as np
from pathlib import Path
import argparse


def generate_dataset(output, count, width, height):
    output_dir = Path(output)
    output_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(42)

    for i in range(count):

        # Generate a grayscale background.
        image = rng.integers(
            0, 80, size=(height, width), dtype=np.uint8
        )

        # Generate a random rectangle.
        x = rng.integers(0, width // 2)
        y = rng.integers(0, height // 2)

        image[y:y + height // 4,
              x:x + width // 4] = 220

        # Generate a circle.
        yy, xx = np.ogrid[:height, :width]

        cx = rng.integers(width // 4, 3 * width // 4)
        cy = rng.integers(height // 4, 3 * height // 4)

        radius = min(width, height) // 8

        mask = (xx - cx)**2 + (yy - cy)**2 <= radius**2

        image[mask] = 150

        # Save the image in binary PGM format.
        filename = output_dir / f"image_{i + 1:04d}.pgm"

        with open(filename, "wb") as file:
            file.write(
                f"P5\n{width} {height}\n255\n".encode()
            )
            file.write(image.tobytes())

        if (i + 1) % 100 == 0:
            print(f"Generated {i + 1}/{count} images")

    print(f"Dataset generation complete: {count} images")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Generate grayscale image dataset"
    )

    parser.add_argument("--output", default="dataset")
    parser.add_argument("--count", type=int, default=500)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--height", type=int, default=256)

    args = parser.parse_args()

    generate_dataset(
        args.output,
        args.count,
        args.width,
        args.height
    )
