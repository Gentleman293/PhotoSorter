import json

from photosorter import core


def test_normalize():
    assert core.normalize("Hazbin_Hotel-01!") == "hazbinhotel01"
    assert core.normalize("Фото 2024") == "фото2024"


def test_list_categories_ignores_service_folders(tmp_path):
    for name in ("b", "A", "_thumbs", "$RECYCLE.BIN", ".git",
                 "System Volume Information"):
        (tmp_path / name).mkdir()
    (tmp_path / "file.txt").write_text("x")
    assert [p.name for p in core.list_categories(tmp_path)] == ["A", "b"]


def test_get_photos_only_images_in_folder(tmp_path):
    (tmp_path / "a.JPG").write_bytes(b"x")
    (tmp_path / "b.txt").write_bytes(b"x")
    (tmp_path / "._c.png").write_bytes(b"x")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "d.png").write_bytes(b"x")
    assert [p.name for p in core.get_photos(tmp_path)] == ["a.JPG"]


def test_detect_by_name_and_aliases(tmp_path):
    nature, city = tmp_path / "nature", tmp_path / "city"
    folders = [nature, city]
    aliases = {nature: ["forest"], city: []}
    assert core.detect(tmp_path / "my_Nature_1.jpg", folders, aliases) == nature
    assert core.detect(tmp_path / "forest-trip.jpg", folders, aliases) == nature
    assert core.detect(tmp_path / "city.jpg", folders, aliases) == city
    assert core.detect(tmp_path / "IMG_0001.jpg", folders, aliases) is None
    # совпадение сразу с двумя папками - не угадываем
    assert core.detect(tmp_path / "forest_city.jpg", folders, aliases) is None


def test_free_path_does_not_overwrite(tmp_path):
    (tmp_path / "a.jpg").write_bytes(b"1")
    (tmp_path / "a_1.jpg").write_bytes(b"2")
    assert core.free_path(tmp_path, "a.jpg").name == "a_2.jpg"
    assert core.free_path(tmp_path, "b.jpg").name == "b.jpg"


def test_hints_and_prompts(tmp_path):
    nature, city = tmp_path / "nature", tmp_path / "Big_City"
    (tmp_path / core.HINTS_FILE).write_text(json.dumps({
        "Nature": {"aliases": ["forest", " "], "prompts": ["a forest"]},
        "broken": "not a dict",
    }), encoding="utf-8")
    hints = core.load_hints(tmp_path)
    assert core.aliases_for([nature, city], hints) == {nature: ["forest"],
                                                      city: []}
    assert core.prompts_for([nature, city], hints) == {
        nature: ["a forest"], city: ["a photo of Big City"]}


def test_bad_hints_file_is_ignored(tmp_path):
    (tmp_path / core.HINTS_FILE).write_text("{oops", encoding="utf-8")
    assert core.load_hints(tmp_path) == {}
    (tmp_path / core.HINTS_FILE).write_text("[1, 2]", encoding="utf-8")
    assert core.load_hints(tmp_path) == {}


def test_pad_square_keeps_whole_image():
    from PIL import Image

    img = Image.new("RGB", (100, 40), (255, 0, 0))
    square = core.pad_square(img)
    assert square.size == (100, 100)
    assert square.getpixel((50, 50)) == (255, 0, 0)
    assert square.getpixel((50, 2)) == (128, 128, 128)
