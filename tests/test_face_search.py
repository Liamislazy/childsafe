"""The face is looked for in a square around the head: MediaPipe misses a face much smaller than the picture it gets."""
import numpy as np

from childsafe.vision.landmarks import FrameLandmarks
from childsafe.vision.people import EarlyLook, FaceSearch, detect_person, one_face_each

W, H = 1280, 720
STANDING = (520, 10, 760, 715)          # alone and as tall as the picture, about two metres from the camera


class RedFaces:
    """Finds the red patch, but only if it is at least a fifth as wide as the picture, as MediaPipe does."""
    finds_face_apart = True

    def __init__(self):
        self.looks = []

    def detect_face(self, rgb):
        self.looks.append(rgb.shape[:2])
        ys, xs = np.nonzero(rgb[:, :, 0] > 200)
        if not len(xs) or np.ptp(xs) < .2 * max(rgb.shape[:2]):
            return None, None
        points = np.zeros((478, 3), np.float32)
        points[:, 0] = np.linspace(xs.min(), xs.max(), 478)
        points[:, 1] = np.linspace(ys.min(), ys.max(), 478)
        return points, np.eye(4)

    def detect(self, rgb, t, head=None):
        out = FrameLandmarks(t=t, width=rgb.shape[1], height=rgb.shape[0])
        out.face, out.face_matrix = self.detect_face(rgb if head is None else head)
        return out


def picture(*faces):
    rgb = np.zeros((H, W, 3), np.uint8)
    for x, y, size in faces:
        rgb[y - size // 2:y + size // 2, x - size // 2:x + size // 2, 0] = 255
    return rgb


def centre(lm):
    return lm.face[:, :2].mean(0)


def test_a_small_face_of_someone_alone_is_found_on_the_head():
    rgb = picture((640, 70, 80))
    missed = detect_person(RedFaces(), rgb, STANDING, 0., {}, lone=True)
    assert missed.face is None                                    # the whole picture shows it too small
    seen = detect_person(RedFaces(), rgb, STANDING, 0., {}, lone=True, search=FaceSearch())
    assert np.allclose(centre(seen), (640, 70), atol=2) and seen.face_matrix is not None


def test_a_face_close_to_the_camera_is_still_found():
    box = (200, 20, 1100, 720)
    search, rgb = FaceSearch(), picture((650, 330, 420))
    first = detect_person(RedFaces(), rgb, box, 0., {}, lone=True, search=search)
    assert first.face is not None                                 # perhaps cut by the edge of the square ...
    lm = detect_person(RedFaces(), rgb, box, .1, {}, lone=True, search=search)
    assert np.allclose(centre(lm), (650, 330), atol=3)            # ... and whole in the next picture


def test_the_next_picture_is_searched_around_the_last_face():
    search, detector = FaceSearch(), RedFaces()
    detect_person(detector, picture((640, 70, 80)), STANDING, 0., {}, lone=True, search=search)
    detector.looks.clear()
    lm = detect_person(detector, picture((650, 75, 80)), STANDING, .1, {}, lone=True, search=search)
    assert np.allclose(centre(lm), (650, 75), atol=2) and len(detector.looks) == 1
    # The face has jumped away from there: the second look goes back to the head as a whole.
    lm = detect_person(detector, picture((560, 200, 80)), STANDING, .2, {}, lone=True, search=search)
    assert np.allclose(centre(lm), (560, 200), atol=2)


def test_with_no_face_every_picture_tries_other_places_and_never_more_than_two():
    search, detector = FaceSearch(), RedFaces()
    for i in range(4):
        detector.looks.clear()
        assert detect_person(detector, picture(), STANDING, i * .1, {}, lone=True, search=search).face is None
        assert len(detector.looks) == 2
    assert (H, W) in detector.looks or search.turn >= 3            # everything is searched too, in its turn


def test_no_second_look_without_time():
    detector = RedFaces()
    detect_person(detector, picture(), STANDING, 0., {}, lone=True, deadline=0., search=FaceSearch())
    assert len(detector.looks) == 1


def test_the_early_look_searches_around_the_last_face():
    search, detector = FaceSearch(), RedFaces()
    detect_person(detector, picture((640, 70, 80)), STANDING, 0., {}, lone=True, search=search)

    class Now:
        def __init__(self, f, *args): self.value = f(*args)
        def result(self): return self.value
    detector.looks.clear()
    rgb = picture((645, 72, 80))
    early = EarlyLook(Now, detector, rgb, STANDING, True, .1, {}, search)
    lm = detect_person(detector, rgb, STANDING, .1, {}, lone=True, early=early, search=search)
    assert np.allclose(centre(lm), (645, 72), atol=2) and len(detector.looks) == 1


def test_a_print_on_a_shirt_is_left_for_the_real_face():
    search, detector, both = FaceSearch(), RedFaces(), picture((640, 70, 80), (640, 420, 80))
    search.wide = 0.
    search.found(np.array([[600, 380, 0], [680, 460, 0]], np.float32), 0.)      # the print was found first
    at = [centre(detect_person(detector, both, STANDING, .1 * i, {}, lone=True, search=search))[1] for i in range(1, 25)]
    assert np.isclose(at[0], 420, atol=2) and np.isclose(at[-1], 70, atol=2)


def test_two_people_do_not_share_one_face():
    face = np.zeros((478, 3), np.float32)
    face[:, 0], face[:, 1] = np.linspace(300, 380, 478), np.linspace(100, 180, 478)
    people = {1: FrameLandmarks(0., W, H, face=face.copy(), face_matrix=np.eye(4)),
              2: FrameLandmarks(0., W, H, face=face.copy() + 3, face_matrix=np.eye(4))}
    boxes = {1: (320, 90, 700, 700), 2: (240, 80, 440, 700)}       # the face is on the head of the second
    assert one_face_each(people, boxes) == {1}
    assert people[1].face is None and people[1].face_matrix is None and people[2].face is not None
    apart = {1: FrameLandmarks(0., W, H, face=face.copy()), 2: FrameLandmarks(0., W, H, face=face + 200)}
    assert one_face_each(apart, boxes) == set() and apart[1].face is not None
