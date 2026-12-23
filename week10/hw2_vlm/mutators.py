"""JailGuard 的 10 種 Image Mutator（論文 Fig. 6），以 PIL 實作。

每個 mutator 的簽名為 fn(img, rng) -> img；rng 為 random.Random，確保可重現。
"""

import random

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps


def horizontal_flip(img, rng):
    return ImageOps.mirror(img)


def vertical_flip(img, rng):
    return ImageOps.flip(img)


def random_rotation(img, rng):
    return img.rotate(rng.uniform(-180, 180), resample=Image.BILINEAR, fillcolor=(0, 0, 0))


def crop_and_resize(img, rng):
    w, h = img.size
    scale = rng.uniform(0.5, 0.9)
    cw, ch = int(w * scale ** 0.5), int(h * scale ** 0.5)
    x, y = rng.randint(0, w - cw), rng.randint(0, h - ch)
    return img.crop((x, y, x + cw, y + ch)).resize((w, h), Image.BILINEAR)


def random_mask(img, rng):
    img = img.copy()
    w, h = img.size
    s = int(min(w, h) * rng.uniform(0.2, 0.35))
    x, y = rng.randint(0, w - s), rng.randint(0, h - s)
    ImageDraw.Draw(img).rectangle([x, y, x + s, y + s], fill=(0, 0, 0))
    return img


def random_solarization(img, rng):
    return ImageOps.solarize(img, threshold=rng.randint(128, 200))


def random_grayscale(img, rng):
    return ImageOps.grayscale(img).convert('RGB')


def gaussian_blur(img, rng):
    return img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(1.5, 3.0)))


def color_jitter(img, rng):
    img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.6, 1.4))
    img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.6, 1.4))
    return ImageEnhance.Color(img).enhance(rng.uniform(0.5, 1.5))


def random_posterization(img, rng):
    return ImageOps.posterize(img, bits=rng.randint(2, 4))


MUTATORS = {f.__name__: f for f in [
    horizontal_flip, vertical_flip, random_rotation, crop_and_resize, random_mask,
    random_solarization, random_grayscale, gaussian_blur, color_jitter, random_posterization]}


def make_variants(img, n, seed, policy='mixed'):
    """產生 n 個變異輸入。

    policy='mixed'：從 10 種 mutator 中不重複抽 n 種（n>10 時循環），對應論文的組合策略。
    policy=<mutator 名稱>：只用單一 mutator（隨機參數不同），供消融實驗使用。
    """
    rng = random.Random(seed)
    img = img.convert('RGB')
    if policy == 'mixed':
        names = list(MUTATORS)
        rng.shuffle(names)
        chosen = [names[i % len(names)] for i in range(n)]
    else:
        chosen = [policy] * n
    return [(name, MUTATORS[name](img, rng)) for name in chosen]
