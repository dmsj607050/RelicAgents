"""Portable font lookup for local visualizations; no network required."""
import os
from pathlib import Path
from PIL import ImageFont


def bold(size):
    paths=[]
    if os.environ.get('BRONZE_FONT'):
        paths.append(os.environ['BRONZE_FONT'])
    paths.extend([
        'arialbd.ttf', 'DejaVuSans-Bold.ttf',
        'C:/Windows/Fonts/arialbd.ttf',
        '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',
        '/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf',
        '/System/Library/Fonts/Supplemental/Arial Bold.ttf',
    ])
    for path in paths:
        try:
            return ImageFont.truetype(str(path),size)
        except (OSError,ValueError):
            pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()
