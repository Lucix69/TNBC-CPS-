# wsi_utils.py
from PIL import Image
import math

def get_thumbnail(path, max_size=1024):
    img = Image.open(path).convert("RGB")
    img.thumbnail((max_size, max_size))
    return img


def iterate_tiles(image_path, tile_size=256, max_tiles=None):
    """
    Yields:
    {
        "tile_id": int,
        "image": PIL.Image,
        "x": int,
        "y": int,
        "level": int,
        "tile_size": int
    }
    """
    img = Image.open(image_path).convert("RGB")
    width, height = img.size

    tile_id = 0

    for y in range(0, height, tile_size):
        for x in range(0, width, tile_size):

            if max_tiles is not None and tile_id >= max_tiles:
                return

            tile = img.crop((x, y, x + tile_size, y + tile_size))

            yield {
                "tile_id": tile_id,
                "image": tile,
                "x": x,
                "y": y,
                "level": 0,
                "tile_size": tile_size
            }

            tile_id += 1
