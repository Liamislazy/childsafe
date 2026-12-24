"""Everyday photos for the object classifier: which boxes to use, then download the pictures.

    python scripts/build_everyday_set.py --labels      # label files of Open Images, COCO and LVIS (4 GB) as small tables
    python scripts/build_everyday_set.py --plan        # writes data/external/everyday/boxes.csv, downloads nothing
    python scripts/build_everyday_set.py --download    # the pictures in that list (resumes where it stopped)

Sources: Open Images V7 (boxes CC BY 4.0, pictures CC BY 2.0) and COCO 2017 with LVIS v1 labels (labels CC BY 4.0,
pictures under their Flickr licences, research use). Label tables come from data/external/openimages/boxes_*.pkl and
data/external/coco/*.pkl. Pictures labelled Boy/Girl, or whose caption mentions a child, are left out.

Parts (column `part`):
  train   Open Images train + COCO train2017, without any photographer or photo of the parts below
  dev     Open Images validation + 5% of the COCO train2017 pictures: for choices
  old     the 195 objects scored in docs/visef/kien_truc.md (looked at three times before)
  test    Open Images test: for the final score only
  coco    COCO val2017, which YOLO never trained on: for the final score only
"""
import argparse
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]
OUT = ROOT / 'data/external/everyday'
OI = ROOT / 'data/external/openimages'
COCO = ROOT / 'data/external/coco'
SHARP = ('fork', 'knife', 'scissors')


def words(text):
    return [w.strip() for w in text.replace('\n', ' ').split(',') if w.strip()]


OPEN_IMAGES = {
    'knife': 'Knife, Kitchen knife', 'fork': 'Fork', 'spoon': 'Spoon', 'scissors': 'Scissors', 'pen': 'Pen', 'coin': 'Coin',
    'ball': 'Ball, Football, Tennis ball, Volleyball (Ball), Rugby ball, Cricket ball, Golf ball',
    'toy': 'Toy, Doll, Teddy bear', 'socket': 'Power plugs and sockets', 'heater': 'Heater',
    'fruit': '''Apple, Banana, Orange, Grape, Strawberry, Lemon, Pear, Peach, Pineapple, Watermelon, Mango, Tomato, Carrot,
        Broccoli, Cucumber, Potato, Bell pepper, Pomegranate, Cantaloupe, Grapefruit, Mushroom''',
    'food': '''Bread, Cookie, Muffin, Cake, Sandwich, Pizza, Hamburger, Croissant, Doughnut, Candy, Snack, Cheese, Ice cream,
        French fries, Pretzel, Pancake, Waffle, Hot dog, Popcorn, Bagel, Taco, Burrito, Sushi, Submarine sandwich''',
    'other': '''Human hand, Glasses, Sunglasses, Mobile phone, Remote control, Coffee cup, Mug, Bottle, Drinking straw, Toothbrush,
        Book, Watch, Spatula, Ladle, Whisk, Measuring cup, Baseball bat, Flute, Lipstick, Perfume, Necklace, Earrings, Ruler,
        Stapler, Calculator, Computer mouse, Computer keyboard, Headphones, Camera, Handbag, Backpack, Umbrella, Hat, Sock, Glove,
        Scarf, Tie, Belt, Toilet paper, Paper towel, Box, Envelope, Flowerpot, Candle, Light bulb, Tin can, Wine glass, Beer,
        Bowl, Plate, Saucer, Teapot, Jug, Cutting board, Frying pan, Food processor, Blender, Hammer, Ratchet (Device), Flashlight,
        Microphone, Musical keyboard, Guitar, Drum, Clock, Alarm clock, Soap dispenser, Hair dryer, Tablet computer, Ring binder,
        Plastic bag, Picture frame, Door handle, Cosmetics, Pencil case, Bracelet, Goggles, Harmonica, Maracas, Tap'''}
LVIS = {
    'knife': 'steak_knife, pocketknife, dagger', 'spoon': 'soupspoon, wooden_spoon', 'scissors': 'shears',
    'pen': 'pen, pencil, marker, crayon', 'coin': 'coin, penny_(coin)', 'socket': 'wall_socket', 'heater': 'heater, radiator',
    'toy': 'toy, doll, figurine, rag_doll', 'ball': 'ball, soccer_ball, basketball, tennis_ball, beachball, volleyball, football_(American)',
    'fruit': '''tomato, strawberry, grape, lemon, lime, pear, watermelon, cucumber, bell_pepper, onion, potato, pineapple, blueberry,
        avocado, cauliflower, pepper, edible_corn, mushroom, celery, kiwi_fruit, mandarin_orange, peach, cherry, raspberry, blackberry,
        zucchini, eggplant, radish, sweet_potato, green_bean, pea_(food), pumpkin, melon, mango, apricot, fig_(fruit), prune, date_(fruit),
        lettuce, cabbage, asparagus, artichoke, garlic, turnip, cantaloup, papaya, persimmon''',
    'food': '''bread, cookie, cupcake, pastry, bun, sausage, pancake, waffle, bagel, muffin, crescent_roll, candy_bar, birthday_cake,
        pretzel, quesadilla, burrito, hamburger, biscuit_(bread), cracker, icecream, crisp_(potato_chip), chocolate_bar, meatball,
        toast_(food), brownie, lollipop, mint_candy, salami, omelet, egg, egg_yolk, ham, candy_cane, truffle_(chocolate), taco,
        wedding_cake, chocolate_cake, pie, tortilla, sushi, shrimp, beef_(food), chicken_(food)''',
    # Left out: neither clearly dangerous for this project nor safe, or things for babies.
    'skip': '''razorblade, needle, skewer, toothpick, chopstick, screwdriver, syringe, handsaw, axe, sword, corkscrew, can_opener,
        peeler_(tool_for_fruit_and_vegetables), nailfile, safety_pin, pin_(non_jewelry), bobby_pin, hairpin, knitting_needle, pitchfork,
        cigarette, bolt, screw, nail, drill, pacifier, baby_buggy, crumb, person, tweezers, dart, scraper, spear, letter_opener, sickle,
        stirrer, straight_pin, thumbtack, ice_pick, eyedropper, thermometer, cork_(bottle_plug), baseball, softball, golfball, bead,
        button, marble, bowling_ball, ping-pong_ball, cork, tongs, spork, runny_nose, silverware'''}
COCO80 = {
    'knife': 'knife', 'fork': 'fork', 'spoon': 'spoon', 'scissors': 'scissors', 'ball': 'sports ball', 'toy': 'teddy bear',
    'fruit': 'banana, apple, orange, broccoli, carrot', 'food': 'sandwich, hot dog, pizza, donut, cake',
    'other': '''toothbrush, cell phone, remote, bottle, cup, wine glass, bowl, book, clock, vase, hair drier, mouse, keyboard, tie,
        umbrella, handbag, backpack, frisbee, baseball bat, baseball glove, tennis racket, laptop'''}
# LVIS names for something COCO80 already labels.
TWICE = set(words('''knife, fork, spoon, scissors, teddy_bear, banana, apple, orange_(fruit), broccoli, carrot, sandwich, doughnut, pizza,
    cake, toothbrush, cellular_telephone, remote_control, bottle, cup, mug, wineglass, bowl, book, clock, vase, hair_dryer, tie, necktie,
    umbrella, handbag, backpack, frisbee, baseball_bat, baseball_glove, tennis_racket, laptop_computer, computer_keyboard,
    mouse_(computer_equipment), wine_bottle, beer_bottle, water_bottle, dog, cat, horse, sheep, cow, elephant, bear, zebra, giraffe,
    alarm_clock, wall_clock, bow-tie, soup_bowl'''))
# Objects a camera could take for cutlery, scissors or pens: more of them.
CONFUSED = set(words('''Toothbrush, Drinking straw, Spatula, Ladle, Whisk, Baseball bat, Flute, Lipstick, Ruler, Glasses, Sunglasses, Remote control,
    Mobile phone, Human hand, Hammer, Flashlight, Microphone, Umbrella, Computer mouse, Ratchet (Device), Tie, Watch, Bottle, Stapler,
    toothbrush, cell phone, remote, tie, umbrella, baseball bat, spatula, ladle, whisk, straw_(for_drinking), hairbrush, comb, paintbrush, handle,
    ski_pole, pliers, wrench, hammer, clothespin, clip, key, sunglasses, spectacles, flute_glass, belt, strap, watch, chopping_board,
    napkin, earphone, scrubbing_brush, rolling_pin, lightbulb, candle, flashlight, bottle_opener, stapler_(stapling_machine), ruler, wristband'''))
CAPS = {'knife': 7000, 'fork': 6000, 'spoon': 6000, 'scissors': 4000, 'pen': 3000, 'coin': 700, 'socket': 1500, 'heater': 400,
        'ball': 2200, 'toy': 3000, 'fruit': 4500, 'food': 4500, 'other': 15000}


def names(table):
    return {n: c for c, text in table.items() for n in words(text)}


def photo_id(url):
    found = re.search(r'/(\d{5,})_[0-9a-f]+', str(url))
    return found.group(1) if found else ''


def open_images(split):
    d = pd.read_pickle(OI / f'boxes_{split}.pkl')
    d['object'] = d.label.map(names(OPEN_IMAGES))
    d = d.dropna(subset='object')
    return pd.DataFrame(dict(image='oi_' + d.ImageID, name=d.label, object=d.object, x0=d.XMin, y0=d.YMin, x1=d.XMax, y1=d.YMax,
                             long=np.maximum(d.XMax - d.XMin, d.YMax - d.YMin) * 1024, author=d.Author, photo=d.OriginalURL.map(photo_id),
                             url=f'https://open-images-dataset.s3.amazonaws.com/{split}/' + d.ImageID + '.jpg'))


def coco():
    """COCO80 names from the COCO boxes, everything else from LVIS (which labels only part of the pictures)."""
    kids = set(pd.read_pickle(COCO / 'maybe_children.pkl'))
    rest, parts = names(LVIS), []
    for file, table in (('coco_train', names(COCO80)), ('coco_val', names(COCO80)), ('lvis_train', None), ('lvis_val', None)):
        d = pd.read_pickle(COCO / f'{file}.pkl')
        d = d[~d.image_id.isin(kids) & (d.crowd == 0)]
        d['object'] = (d.label.map(table) if table else d.label.map(lambda n: 'skip' if n in TWICE else rest.get(n, 'other')))
        parts.append(d[d.object.notna() & (d.object != 'skip')])
    d = pd.concat(parts)
    url = d.url.where(d.url != '', 'http://images.cocodataset.org/train2017/' + d.image_id.astype(str).str.zfill(12) + '.jpg')
    return pd.DataFrame(dict(image='coco_' + d.image_id.astype(str).str.zfill(12), name=d.label, object=d.object, x0=d.x / d.width,
                             y0=d.y / d.height, x1=(d.x + d.w) / d.width, y1=(d.y + d.h) / d.height, long=np.maximum(d.w, d.h),
                             author='', photo=d.flickr.map(photo_id), url=url)), url.str.contains('val2017')


def limit(d, caps, per_name, seed=0):
    """Random objects: at most two of one kind in a picture, per_name(kind) of one name and caps[object] of one class."""
    d = d.sample(frac=1, random_state=seed)
    d = d[d.groupby(['image', 'object']).cumcount() < 2]
    d = d[d.groupby('name').cumcount() < d.name.map(per_name)]
    return d[d.groupby('object').cumcount() < d.object.map(caps)]


CHILD = re.compile(r"\b(child|children|kid|kids|boy|boys|girl|girls|baby|babies|toddler|toddlers|infant|infants|son|daughter|teen|teenager|"
                   r"teenagers|student|students|youth|youngster|newborn|school|schoolchildren|little league|"
                   r"young (man|woman|lady|person|people|male|female))\b", re.I)
OUTLINE = re.compile(rb'"segmentation": ?(?:\[\[[^\]]*\](?:, ?\[[^\]]*\])*\]|\{[^}]*\}|\[\]),? ?')


def fetch(url, path):
    import shutil
    import urllib.request
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        print('downloading', url, flush=True)
        part = path.with_suffix('.part')
        with urllib.request.urlopen(url, timeout=60) as r, open(part, 'wb') as f:
            shutil.copyfileobj(r, f, 1 << 20)
        part.replace(path)
    return path


def coco_table(stream):
    """Boxes of a COCO or LVIS file. The outlines are dropped while reading, so 1 GB of JSON fits in little memory."""
    import json
    parts, rest = [], b''
    while True:
        chunk = stream.read(48 << 20)
        rest += chunk
        cut = max(rest.rfind(b'"image_id"'), 0) if chunk else len(rest)      # never inside an outline
        parts.append(OUTLINE.sub(b'', rest[:cut]))
        rest = rest[cut:]
        if not chunk:
            break
    d = json.loads(re.sub(rb', ?\}', b'}', b''.join(parts)))
    name = {c['id']: c['name'] for c in d['categories']}
    boxes = pd.DataFrame([(a['image_id'], name[a['category_id']], *a['bbox'], a.get('iscrowd', 0)) for a in d['annotations']],
                         columns='image_id label x y w h crowd'.split())
    images = pd.DataFrame([(i['id'], i['width'], i['height'], i.get('coco_url', ''), i.get('flickr_url', '')) for i in d['images']],
                          columns='image_id width height url flickr'.split())
    return boxes.merge(images, on='image_id')


def labels():
    import json
    import zipfile
    from fetch_openimages import BASE, META, TRAIN_META
    for rel in [*META.values(), *TRAIN_META]:
        fetch(f'{BASE}/{rel}', OI / 'meta' / Path(rel).name)
    zipped = fetch('http://images.cocodataset.org/annotations/annotations_trainval2017.zip', COCO / 'ann.zip')
    lvis = {k: fetch(f'https://dl.fbaipublicfiles.com/LVIS/lvis_v1_{k}.json.zip', COCO / f'lvis_{k}.zip') for k in ('train', 'val')}
    with zipfile.ZipFile(zipped) as z:
        kids = set()
        for k in ('train', 'val'):
            with z.open(f'annotations/instances_{k}2017.json') as f:
                coco_table(f).to_pickle(COCO / f'coco_{k}.pkl')
            captions = json.loads(z.read(f'annotations/captions_{k}2017.json'))['annotations']
            kids |= {c['image_id'] for c in captions if CHILD.search(c['caption'])}
        pd.Series(sorted(kids)).to_pickle(COCO / 'maybe_children.pkl')
    for k, path in lvis.items():
        with zipfile.ZipFile(path) as z, z.open(f'lvis_v1_{k}.json') as f:
            coco_table(f).to_pickle(COCO / f'lvis_{k}.pkl')
    known = pd.read_csv(OI / 'meta/class-descriptions-boxable.csv', header=None, names=['mid', 'name'])
    known, wanted = dict(zip(known.mid, known.name)), set(names(OPEN_IMAGES))
    for split in ('validation', 'test', 'train'):
        file = 'oidv6-train-annotations-bbox.csv' if split == 'train' else f'{split}-annotations-bbox.csv'
        parts, kids = [], set()
        for d in pd.read_csv(OI / 'meta' / file, chunksize=1_000_000,
                             usecols=['ImageID', 'LabelName', 'XMin', 'XMax', 'YMin', 'YMax', 'IsGroupOf', 'IsDepiction']):
            d['label'] = d.pop('LabelName').map(known)
            kids |= set(d.ImageID[d.label.isin(['Boy', 'Girl'])])
            large = (d.XMax - d.XMin) * (d.YMax - d.YMin) > .002
            parts.append(d[d.label.isin(wanted) & (d.IsGroupOf == 0) & (d.IsDepiction == 0) & large])
        d = pd.concat(parts, ignore_index=True)
        d = d[~d.ImageID.isin(kids)]
        file, keep, parts = ('train-images-boxable-with-rotation.csv' if split == 'train' else f'{split}-images-with-rotation.csv'), set(d.ImageID), []
        for i in pd.read_csv(OI / 'meta' / file, chunksize=500_000, usecols=['ImageID', 'OriginalURL', 'License', 'Author', 'Rotation']):
            parts.append(i[i.ImageID.isin(keep) & (i.Rotation.fillna(0) == 0)])
        d.merge(pd.concat(parts), on='ImageID').to_pickle(OI / f'boxes_{split}.pkl')
        print(split, len(d), 'boxes;', len(kids), 'pictures labelled Boy or Girl left out', flush=True)


def few_authors(d, extra=150, seed=0):
    """Photographers of cutlery, scissors and pens plus some others: everyone in a scored part is lost for training."""
    main = set(d.author[d.object.isin(SHARP + ('spoon', 'pen'))])
    rest = pd.Series(sorted(set(d.author.dropna()) - main))
    return d[d.author.isin(main | set(rest.sample(min(extra, len(rest)), random_state=seed)))]


def plan():
    from evaluate_memory import halves
    low_file = OI / 'lowspec/labels.csv'
    if low_file.is_file():
        low = pd.read_csv(low_file)
        second = halves(low.author.to_numpy(), low.label.to_numpy()) == 1
        old_authors = set(low.author[second])
    else:
        low, second, old_authors = None, None, set()

    c, is_val = coco()
    c, coco_test = c[~is_val], c[is_val]
    held = c.image.drop_duplicates().sample(frac=.05, random_state=1)
    size = lambda d, sharp: d[d.long >= np.where(d.object.isin(SHARP + ('spoon', 'pen')), sharp, 48)]
    score = {**dict.fromkeys(CAPS, 400), **dict.fromkeys(SHARP + ('spoon', 'pen'), 1000), 'other': 1500}
    test = limit(size(few_authors(open_images('test')), 48), score, lambda n: 1000 if n in words('Knife, Kitchen knife, Fork, Spoon, Scissors, Pen, Coin') else 60)
    test = test[~test.author.isin(old_authors)]
    coco_test = limit(size(coco_test, 40), score, lambda n: 1000 if n in SHARP + ('spoon', 'pen', 'pencil') else 40)
    dev = open_images('validation')
    dev = limit(size(few_authors(dev[~dev.author.isin(old_authors | set(test.author))]), 48), score, lambda n: 1000 if n in words('Knife, Kitchen knife, Fork, Spoon, Scissors, Pen') else 60)
    dev_coco = limit(size(c[c.image.isin(held)], 40), {**dict.fromkeys(CAPS, 150), 'other': 700}, lambda n: 1000 if n in SHARP + ('spoon', 'pen') else 30)
    # Rows of the old score, as they were labelled then (empty on fresh cloud VMs without lowspec/).
    if low is not None:
        low['object'] = low.label.map({'bottle': 'other', 'cell phone': 'other', 'toothbrush': 'other'}).fillna(low.label)
        old = low[second].assign(name=lambda d: d.label, image=lambda d: 'oi_' + d.image, photo='', long=np.nan,
                                 url=lambda d: 'https://open-images-dataset.s3.amazonaws.com/validation/' + d.image.str[3:] + '.jpg')
    else:
        old = pd.DataFrame(columns=['image', 'name', 'object', 'x0', 'y0', 'x1', 'y1', 'long', 'author', 'photo', 'url'])
    train_oi = open_images('train')
    closed = (set(test.author.dropna()) | set(dev.author.dropna()) | set(dev_coco.author.dropna()) | old_authors) - {''}
    photos = (set(test.photo.dropna()) | set(dev.photo.dropna()) | set(dev_coco.photo.dropna()) | set(coco_test.photo.dropna())) - {''}
    n = train_oi.object.value_counts()
    train_oi = train_oi[~train_oi.author.fillna('').isin(closed) & ~train_oi.photo.fillna('').isin(photos)]
    print('Open Images training boxes left after removing the photographers of the scored parts:',
          {k: f'{(train_oi.object == k).sum()} of {n[k]}' for k in SHARP})
    c = c[~c.image.isin(held) & ~c.photo.fillna('').isin(photos)]
    many = names({k: ', '.join(t) for k, t in {'x': words('Knife, Kitchen knife, Fork, Spoon, Scissors, Pen, knife, fork, spoon, scissors, pen, pencil, marker')}.items()})
    amount = lambda n: 10 ** 6 if n in many else 420 if n in CONFUSED else 700 if n in ('Coin', 'coin', 'Power plugs and sockets', 'wall_socket', 'toy', 'Toy', 'teddy bear') else 200
    big = lambda n: amount(n) if amount(n) > 200 or n not in lvis_other else 14
    lvis_other = set(c.name[(c.object == 'other') & ~c.name.isin(names(COCO80))]) - CONFUSED
    train = limit(size(pd.concat([train_oi, c]), 36), CAPS, big)
    parts = dict(train=train, dev=pd.concat([dev, dev_coco]), old=old, test=test, coco=coco_test)
    d = pd.concat([v.assign(part=k) for k, v in parts.items()], ignore_index=True)
    d = d[['part', 'image', 'object', 'name', 'x0', 'y0', 'x1', 'y1', 'long', 'author', 'photo', 'url']]
    shared = lambda a, b, k: len((set(d[k][d.part == a].dropna()) & set(d[k][d.part == b].dropna())) - {''})
    for p in ('dev', 'old', 'test', 'coco'):
        assert shared('train', p, 'image') == shared('train', p, 'author') == shared('train', p, 'photo') == 0, p
        assert p == 'dev' or shared('dev', p, 'image') == shared('dev', p, 'author') == 0, p
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT / 'boxes.csv', index=False)
    print(d.groupby(['object', 'part']).size().unstack(fill_value=0).to_string())
    print('pictures', d.groupby('part').image.nunique().to_dict(), 'total', d.image.nunique())


def sharp_pictures():
    """COCO pictures whose complete labels (any size, crowds too) name something dangerous. boxes.csv holds only a choice
    of the labelled objects, so it cannot tell that a picture has no knife. Open Images does not label every knife, so
    its pictures cannot be used to count false alarms."""
    danger = ('fork', 'knife', 'scissors', 'pen', 'coin', 'heater', 'socket')
    found = set()
    for file, table in (('coco_train', names(COCO80)), ('coco_val', names(COCO80)), ('lvis_train', names(LVIS)), ('lvis_val', names(LVIS))):
        d = pd.read_pickle(COCO / f'{file}.pkl')
        # "knife", "steak_knife", "pocketknife", "fork", "pitchfork"... whatever this project calls them
        hit = d.label.map(table).isin(danger) | d.label.str.contains('knife|fork|scissors|shears|blade|razor|dagger|sword|chisel|cleaver', case=False)
        found |= set('coco_' + d.image_id[hit].astype(str).str.zfill(12))
    pd.Series(sorted(found), name='image').to_csv(OUT / 'pictures_with_danger.csv', index=False)
    print(len(found), 'COCO pictures with something dangerous')


def download(workers):
    import requests
    d = pd.read_csv(OUT / 'boxes.csv', usecols=['image', 'url']).drop_duplicates('image')
    folder = OUT / 'pictures'
    folder.mkdir(exist_ok=True)
    have = {p.stem for p in folder.iterdir() if p.suffix == '.jpg'}
    d = d[~d.image.isin(have)]
    print(len(have), 'here,', len(d), 'to download', flush=True)
    sessions = [requests.Session() for _ in range(workers)]

    def one(job):
        i, (image, url) = job
        for _ in range(4):
            try:
                r = sessions[i % workers].get(url, timeout=30)
                if r.status_code == 200 and r.content[:2] == b'\xff\xd8':
                    part = folder / (image + '.part')
                    part.write_bytes(r.content)
                    part.replace(folder / (image + '.jpg'))
                    return len(r.content)
                if r.status_code in (403, 404):
                    break
            except requests.RequestException:
                pass
        return 0

    got = failed = total = 0
    with ThreadPoolExecutor(workers) as pool:
        for n in pool.map(one, enumerate(d.itertuples(index=False, name=None))):
            got, failed, total = got + bool(n), failed + (not n), total + n
            if (got + failed) % 2000 == 0:
                print(got, 'pictures', total >> 20, 'MB', failed, 'failed', flush=True)
    print('done:', got, 'pictures', total >> 20, 'MB', failed, 'failed', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--labels', action='store_true')
    ap.add_argument('--plan', action='store_true')
    ap.add_argument('--download', action='store_true')
    ap.add_argument('--workers', type=int, default=32)
    args = ap.parse_args()
    if args.labels:
        labels()
    if args.plan:
        plan()
        sharp_pictures()
    if args.download:
        download(args.workers)
