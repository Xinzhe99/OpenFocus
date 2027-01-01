"""Detail Brush: softer and fainter background detail beside near objects, when a place is painted again."""
import cv2
import numpy as np
import pytest

from tests.test_openfocus_recover import COUNT, HEIGHT, STEP, WIDTH, _rendered, codes  # noqa: F401
from tests.test_retouch_hidden import _document, _paint
from utils import _retouch_hidden as hidden

WAY = (448, 100), (448, 300), (449, 560)        # down the blurry band beside the stem
BAND = np.s_[120:540, 444:460]
LAST = COUNT - 1


def _photos(background, stem_color):
    """Photos of a stem in front of a background that only the last photo has in focus."""
    rng = np.random.default_rng(3)
    stem = np.zeros((HEIGHT, WIDTH), np.float32)
    stem[:, 360:440] = 1
    photos = []
    for index in range(COUNT):
        cover = cv2.GaussianBlur(stem, (0, 0), .5 + 1.8 * abs(index - 1))[..., None]
        behind = cv2.GaussianBlur(background, (0, 0), .3 + 1.4 * (LAST - index))
        image = cover * np.float32(stem_color) + (1 - cover) * behind + rng.normal(0, 1, background.shape)
        photos.append(np.clip(np.rint(image), 0, 255).astype(np.uint8))
    return photos


def _beads(sigma, level, strength, seed=5):
    """A dark background with soft bright spots."""
    texture = cv2.GaussianBlur(np.random.default_rng(seed).normal(0, 1, (HEIGHT, WIDTH)).astype(np.float32), (0, 0), sigma)
    return np.repeat((level + strength * np.maximum(texture / texture.std(), -1))[..., None], 3, 2)


def _last_codes(codes):  # noqa: F811
    """The background is taken from the last photo."""
    return np.where(codes > 2 * STEP, LAST * STEP, codes).astype(np.uint16)


def _merged_softly(photos, codes):
    """The merged picture with the change of photo spread over a few pixels, as the depth of a render does."""
    near = cv2.GaussianBlur((codes == STEP).astype(np.float32), (0, 0), 4.)[..., None]
    return np.rint(near * photos[1] + (1 - near) * photos[LAST]).astype(np.uint8)


def _shown(picture, background):
    """How much of the background's softer detail the picture shows in the band."""
    parts = [cv2.GaussianBlur(np.asarray(part, np.float32), (0, 0), 1.) for part in (picture, background)]
    shown, wanted = ((part - cv2.GaussianBlur(part, (0, 0), 5.))[BAND] for part in parts)
    return float((shown * wanted).sum() / (wanted * wanted).sum())


@pytest.fixture(scope='module')
def dark(codes):  # noqa: F811
    background = _beads(2.2, 26, 5)
    photos, depth = _photos(background, (150, 165, 190)), _last_codes(codes)
    return _merged_softly(photos, depth), photos, depth, background


def test_soft_detail_in_the_dark_comes_back(dark):
    plain, photos, depth, background = dark
    doc = _document(plain, photos, depth)
    before = _shown(doc.working, background)
    # The first step finds little here, and the second one adds the soft detail.
    assert [_paint(doc, *WAY) for _ in range(3)][1:] == [hidden.CLEAREST] * 2
    assert before < .25 and .4 < _shown(doc.working, background) < .8
    # without dark holes and without a change of the stem
    around = cv2.GaussianBlur(plain.astype(np.float32), (0, 0), 8.)[BAND]
    assert (doc.working[BAND] > .25 * around).all()
    assert np.abs(doc.working.astype(int) - plain)[:, 370:425].max() <= 2


def _recovery(plain, photos, depth):
    from fusion_methods._openfocus_recover import DetailRecovery
    step = DetailRecovery(depth, STEP, COUNT)
    step.keeps_setting = True
    return step, step.apply(plain.copy(), lambda index: (photos[index], 256))


@pytest.mark.parametrize('level, strength, doubt', [(25, 4, (0, .1)), (170, 4, (.9, 1)), (170, 40, (0, .2))])
def test_faint_detail_in_a_bright_blur_may_be_noise(dark, level, strength, doubt):
    from fusion_methods._openfocus_recover_soft import doubtful
    plain, photos, depth, _background = dark
    step, _once = _recovery(plain, photos, depth)
    texture = cv2.GaussianBlur(np.random.default_rng(1).normal(0, 1, (HEIGHT, WIDTH, 3)).astype(np.float32), (0, 0), .8)
    photo = np.clip(level + strength * texture / texture.std(), 0, 255)
    beside = doubtful(step, LAST, photo, hidden._fine(photo))[BAND]
    assert doubt[0] <= beside.mean() <= doubt[1]


def test_what_shines_through_an_object_is_not_painted_onto_it(dark):
    from fusion_methods._openfocus_recover_soft import doubtful
    plain, photos, depth, _background = dark
    step, _once = _recovery(plain, photos, depth)
    photo = _beads(1., 90, 30)
    behind, itself = (doubtful(step, index, photo, hidden._fine(photo))[120:540, 366:434] for index in (LAST, 1))
    assert behind.min() > .95 and itself.mean() < .2


def test_a_blurry_place_gets_the_second_step_right_away(codes):  # noqa: F811
    """The first step has detail to add above, but nothing here."""
    background = _beads(2.2, 26, 8)
    background[:HEIGHT // 2] = _beads(2., 60, 25)[:HEIGHT // 2]
    photos, depth = _photos(background, (150, 165, 190)), _last_codes(codes)
    depth[HEIGHT // 2:, 314:486] = STEP         # the blurry band is wider here
    doc = _document(_rendered(photos, depth), photos, depth)
    below = 462, HEIGHT // 2 + 45
    assert doc.find_detail(448, HEIGHT // 2 - 60)[1] == hidden.RECOVERED
    assert doc.find_detail(*below)[1] == hidden.CLEAREST
    assert doc.find_detail(402, HEIGHT // 2 - 60)[1] == hidden.RECOVERED         # on the stem


def test_after_a_stroke_without_effect_comes_the_second_step(dark):
    _plain, photos, depth, _background = dark
    doc = _document(_plain, photos, depth)
    doc.detail_step = hidden.RECOVERED
    assert doc.begin_stroke(402, 200) and doc.end_stroke() == 'empty'       # on the stem
    assert doc.hidden_detail.in_vain(405, 200, 20) and not doc.hidden_detail.in_vain(448, 300, 20)
    found = doc.find_detail(405, 200)
    assert found is None or found[1] == hidden.CLEAREST


def test_what_the_setting_adds_does_not_change(dark):
    """Keeping what was found out for the second step leaves the first as it is."""
    from fusion_methods._openfocus_recover import DetailRecovery
    plain, photos, depth, _background = dark
    results = []
    for keeps in (False, True):
        step = DetailRecovery(depth, STEP, COUNT)
        step.keeps_setting = keeps
        results.append(step.apply(plain.copy(), lambda index: (photos[index], 256)))
        assert (step.setting is not None) == keeps
    np.testing.assert_array_equal(*results)


def test_the_search_for_softer_detail_can_be_canceled(dark):
    from fusion_methods._openfocus_recover_soft import add_softer
    plain, photos, depth, _background = dark
    step, once = _recovery(plain, photos, depth)

    def cancel():
        raise InterruptedError
    with pytest.raises(InterruptedError):
        add_softer(step, once.copy(), plain, lambda index: (photos[index], 256), cancel)
