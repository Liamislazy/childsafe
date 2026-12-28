"""The one-minute silence on the demo page: it ends by itself, and never hides something new or worse."""
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

PAGE = Path('src/childsafe/web/static/index.html').read_text(encoding='utf-8')


@pytest.mark.skipif(not shutil.which('node'), reason='needs node')
def test_silence_ends_after_a_minute_and_for_anything_new_or_worse():
    code = re.search(r"const HUSH_MS.*?(?=\nconst tone = )", PAGE, re.S)[0]
    script = '''
let now = 0; const performance = { now: () => now }, button = {}, $ = () => button;
let sim = null, simEscalated = false, info = {}, running = true, lastShownLevel = 0; const setInterval = () => {}, setTimeout = () => {};
''' + code + '''
const out = {}, press = (level) => { now += 1e6; hush = null; lastShownLevel = level; button.onclick(); };
press(0); out.nothing_to_silence = hushed(2);
press(1); now += 59000; out.within = hushed(1); now += 1001; out.after = hushed(1);
press(1); out.worse = hushed(2); out.stays_on = hushed(1);
press(2); noteLevel(0); now += 4000; noteLevel(2); now += 4000; noteLevel(0); out.short_gap = hushed(2);
now += 5000; noteLevel(0); out.new_alert = hushed(2);
press(2); button.onclick(); out.pressed_again = hushed(2);
console.log(JSON.stringify(out));'''
    out = json.loads(subprocess.run(['node', '-e', script], capture_output=True, text=True, check=True).stdout)
    assert out == dict(nothing_to_silence=False, within=True, after=False, worse=False, stays_on=False,
                       short_gap=True, new_alert=False, pressed_again=False)


def test_every_alarm_sound_asks_whether_it_is_silenced():
    # A lasting yellow beeps like red (2) but is still level 1: the page has to say which level it shows.
    assert len(re.findall(r'beep\(tone\(shown\), shown\.level\)|beep\(\w+, scene\.level\)', PAGE)) == 3
    assert PAGE.count('createOscillator') == 1 and re.search(r"function beep\(level, shownLevel = level\) \{\s*if \(hushed\(shownLevel\)", PAGE)
