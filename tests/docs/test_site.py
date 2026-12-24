"""Chromium smoke tests, enabled explicitly against a completed MkDocs build."""

from __future__ import annotations

import io
import os
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

import pytest

if TYPE_CHECKING:
    from collections.abc import Iterator
    from typing import BinaryIO

    from playwright.sync_api import Browser
    from playwright.sync_api import Page
    from playwright.sync_api import Route

SITE = os.environ.get("CITY2GRAPH_DOCS_SITE")
pytestmark = pytest.mark.skipif(not SITE, reason="Set CITY2GRAPH_DOCS_SITE to a built site")


@pytest.fixture(scope="module")
def docs_server() -> Iterator[str]:
    """Serve the build under the production /latest/ mount point."""
    assert SITE
    root = Path(SITE).resolve()
    assert (root / "index.html").is_file()

    class Handler(SimpleHTTPRequestHandler):
        def translate_path(self, path: str) -> str:
            return super().translate_path(path.removeprefix("/latest"))

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            pass

        def send_head(self) -> BinaryIO | None:
            # Material uses the sitemap to recognise instant-navigation targets.
            # Match mkdocs serve by giving local URLs the test server's port.
            if self.path.partition("?")[0] == "/latest/sitemap.xml":
                sitemap = (
                    (root / "sitemap.xml")
                    .read_text()
                    .replace(
                        "https://city2graph.net",
                        "http://" + self.headers["Host"],
                    )
                    .encode()
                )
                self.send_response(200)
                self.send_header("Content-Type", "application/xml")
                self.send_header("Content-Length", str(len(sitemap)))
                self.end_headers()
                return io.BytesIO(sitemap)
            return super().send_head()

    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, directory=str(root)))
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    yield f"http://127.0.0.1:{server.server_port}/latest/"
    server.shutdown()
    server.server_close()
    worker.join()


@pytest.fixture(scope="module")
def browser() -> Iterator[Browser]:
    """Launch Chromium only for the explicitly requested documentation checks."""
    api = pytest.importorskip("playwright.sync_api")
    with api.sync_playwright() as playwright:
        instance = playwright.chromium.launch()
        yield instance
        instance.close()


@pytest.fixture
def page(browser: Browser) -> Iterator[Page]:
    """Avoid sending test page views to the production analytics property."""
    context = browser.new_context(permissions=["clipboard-read", "clipboard-write"])
    context.route("https://www.googletagmanager.com/**", lambda route: route.fulfill(body=""))
    page = context.new_page()
    page.set_default_timeout(15000)
    yield page
    context.close()


def test_navigation_search_copy_and_analytics(page: Page, docs_server: str) -> None:
    """Keep normal pages and instant navigation functional with one page view each."""
    errors: list[str] = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(docs_server, wait_until="domcontentloaded")
    page.wait_for_function("typeof document$ !== 'undefined'")
    page.wait_for_function(
        "performance.getEntriesByType('resource').some(entry => entry.name.endsWith('/sitemap.xml'))"
    )
    page.evaluate("window.docsNavigationSentinel = true")
    assert page.locator('a[href$="paper.html"] img').count() == 1
    assert page.locator('script[src*="mathjax@"]').count() == 0
    page.locator('.md-tabs a[href$="installation.html"]').click()
    page.wait_for_url("**/installation.html", wait_until="domcontentloaded")
    page.get_by_role("heading", name="Install City2Graph", exact=False).first.wait_for()
    assert page.evaluate("window.docsNavigationSentinel") is True
    # Material closes search 125 ms after navigation, after the new DOM is visible.
    # Let that transition finish before focusing the next interaction.
    page.wait_for_timeout(150)
    page.locator(".md-search__input").click()
    page.locator(".md-search__input").press_sequentially("morphological_graph")
    page.locator(".md-search-result__link").first.wait_for()
    assert page.locator(".md-search-result__link").count() > 0
    page.keyboard.press("Escape")
    page.get_by_role("button", name="Copy to clipboard").first.click()
    page.wait_for_function(
        "navigator.clipboard.readText().then(text => text.includes('pip install'))"
    )
    page.go_back(wait_until="domcontentloaded")
    page.wait_for_url(docs_server, wait_until="domcontentloaded")
    page.get_by_role("heading", name="City2Graph: Geospatial Graphs", exact=False).first.wait_for()
    records = page.evaluate("Array.from(window.dataLayer || [], row => Array.from(row))")
    assert [row[0] for row in records[:3]] == ["consent", "js", "config"]
    assert records[0][2]["analytics_storage"] == "denied"
    assert len([row for row in records if row[0] == "config"]) == 1
    views = [row for row in records if row[:2] == ["event", "page_view"]]
    assert [row[2]["page_path"] for row in views] == [
        "/latest/",
        "/latest/installation.html",
        "/latest/",
    ]
    assert not errors


def test_version_selector_keyboard_and_repeated_events(page: Page, docs_server: str) -> None:
    """Handle delayed Read the Docs data without duplicating version controls."""
    page.goto(docs_server, wait_until="domcontentloaded")
    page.wait_for_function("typeof document$ !== 'undefined'")
    page.wait_for_function(
        "performance.getEntriesByType('resource').some(entry => entry.name.endsWith('/sitemap.xml'))"
    )
    page.evaluate("""() => {
      const versions = {current: {slug: 'latest'}, active: [
        {slug: 'latest', urls: {documentation: '/latest/'}},
        {slug: 'stable', urls: {documentation: '/stable/'}}
      ]};
      for (let i = 0; i < 2; i++) document.dispatchEvent(new CustomEvent(
        'readthedocs-addons-data-ready', {detail: {data: () => ({versions})}}
      ));
    }""")
    button = page.get_by_role("button", name="Select version")
    assert button.count() == 1
    button.focus()
    page.keyboard.press("Enter")
    assert button.get_attribute("aria-expanded") == "true"
    assert page.locator(".md-version__link").first.evaluate(
        "node => node === document.activeElement"
    )
    page.keyboard.press("Escape")
    assert button.get_attribute("aria-expanded") == "false"
    assert button.evaluate("node => node === document.activeElement")
    page.locator('.md-tabs a[href$="installation.html"]').click()
    page.get_by_role("heading", name="Install City2Graph", exact=False).first.wait_for()
    assert button.count() == 1


def test_tutorial_copy_after_instant_navigation(page: Page, docs_server: str) -> None:
    """Keep code copy controls working when a tutorial is opened without a reload."""
    page.goto(docs_server, wait_until="domcontentloaded")
    page.wait_for_function(
        "performance.getEntriesByType('resource').some(entry => entry.name.endsWith('/sitemap.xml'))"
    )
    page.evaluate("window.docsNavigationSentinel = true")
    page.locator('.examples-gallery a[href$="add_metapaths.html"]').click()
    page.get_by_role("heading", name="Metapath Construction for Heterogeneous GNNs").wait_for()
    assert page.evaluate("window.docsNavigationSentinel") is True
    page.get_by_role("button", name="Copy to clipboard").first.click()
    page.wait_for_function("navigator.clipboard.readText().then(text => text.includes('import'))")
    page.go_back(wait_until="domcontentloaded")
    page.get_by_role("heading", name="City2Graph: Geospatial Graphs", exact=False).first.wait_for()
    page.locator('.examples-gallery a[href$="add_metapaths.html"]').click()
    page.get_by_role("heading", name="Metapath Construction for Heterogeneous GNNs").wait_for()
    page.get_by_role("button", name="Copy to clipboard").first.click()
    page.wait_for_function("navigator.clipboard.readText().then(text => text.includes('import'))")


def test_not_found_page_resolves_versioned_assets(page: Page, docs_server: str) -> None:
    """Render the 404 document with the assets from its versioned mount."""
    page.goto(docs_server + "404.html", wait_until="domcontentloaded")
    page.wait_for_function("document.querySelector('.md-header img').naturalWidth > 0")
    assert page.locator(".md-content").is_visible()
    assert page.evaluate("getComputedStyle(document.body).fontFamily").startswith("Inter")


def test_fonts_are_self_hosted(page: Page, docs_server: str) -> None:
    """Load every text font from the site itself, under its licence."""
    requested: list[str] = []
    page.on("request", lambda request: requested.append(request.url))
    page.goto(docs_server + "api/proximity.html", wait_until="load")
    loaded = page.evaluate(
        "document.fonts.ready.then(fonts => [...fonts]"
        ".filter(font => font.status === 'loaded').map(font => font.family.replaceAll('\"', '')))"
    )
    assert {"Inter", "Outfit", "Fira Code"} <= set(loaded)
    assert not [url for url in requested if "fonts.googleapis" in url or "fonts.gstatic" in url]
    assert SITE
    fonts = Path(SITE, "assets/fonts")
    assert sum(font.stat().st_size for font in fonts.glob("*.woff2")) < 120_000
    for name in ("Inter", "FiraCode", "Outfit"):
        assert "SIL OPEN FONT LICENSE" in (fonts / f"OFL-{name}.txt").read_text()


def test_first_paint_uses_site_fonts(page: Page, docs_server: str) -> None:
    """Choose the fonts in CSS alone, so that scripts do not restyle painted text."""
    page.route("**/*.js", lambda route: route.abort())
    page.goto(docs_server, wait_until="load")
    for selector, font in ((".md-content p", "Inter"), (".md-content h1", "Outfit")):
        family = page.locator(selector).first.evaluate("node => getComputedStyle(node).fontFamily")
        assert family.startswith(f'{font}, "{font} Fallback"')


@pytest.mark.parametrize("width", [390, 1350])
def test_home_page_badges_do_not_shift_content(page: Page, docs_server: str, width: int) -> None:
    """Hold the place of external badges whether they load, change or fail."""

    def answer(route: Route, size: int | None) -> None:
        if size is None:
            route.abort()
        else:
            svg = f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="20"/>'
            route.fulfill(content_type="image/svg+xml", body=svg)

    boxes = []
    for size in (None, 60, 300):
        page.unroute_all()
        page.route(lambda url: not url.startswith(docs_server), partial(answer, size=size))
        page.set_viewport_size({"width": width, "height": 900})
        page.goto(docs_server, wait_until="load")
        page.evaluate("document.fonts.ready.then(() => null)")
        badges = page.locator("img.badge")
        assert badges.count() == 9
        boxes.append([badges.nth(index).bounding_box() for index in range(9)])
    assert boxes[0] == boxes[1] == boxes[2]


def test_home_page_hero_is_light() -> None:
    """Keep the first image small while social previews use the PNG."""
    from bs4 import BeautifulSoup  # noqa: PLC0415

    assert SITE
    page = BeautifulSoup(Path(SITE, "index.html").read_text(), "html.parser")
    hero = page.select_one(".md-content img")
    assert hero
    assert (hero.get("width"), hero.get("height")) == ("1280", "640")
    assert Path(SITE, str(hero["src"])).stat().st_size < 300_000
    social = page.select_one('meta[property="og:image"]')
    assert social
    assert str(social["content"]).endswith("/assets/logos/social_preview_city2graph.png")


def test_site_payload_budget_and_exclusions() -> None:
    """Keep the largest tutorial small and avoid publishing source-only files."""
    assert SITE
    root = Path(SITE)
    # The original page was 32.5 MB. Retain at least the planned 80% reduction.
    assert (root / "examples/generating_graphs_by_proximity.html").stat().st_size < 6_500_000
    assert not (root / "overrides").exists()
    assert not (root / "hooks.py").exists()
    assert not (root / "examples/data").exists()
    assert not list(root.rglob("*.json.gz"))
    assert not list(root.rglob("*.geojson.gz"))
    assert (root / "assets/examples/synthetic_gtfs_world_isochrones.png").is_file()
    assert not list(root.rglob("*.psd"))
    assert not list(root.rglob("*.pyc"))
    assert not list(root.rglob(".DS_Store"))


@pytest.mark.parametrize("dark", [False, True])
@pytest.mark.parametrize("width", [390, 1440])
def test_responsive_tutorial_layout(
    browser: Browser, docs_server: str, width: int, dark: bool
) -> None:
    """Render tutorial plots and keep navigation usable in both palettes."""
    context = browser.new_context(
        viewport={"width": width, "height": 900},
        color_scheme="dark" if dark else "light",
        reduced_motion="reduce",
    )
    context.add_init_script("window.__city2graphAnalytics = true")
    page = context.new_page()
    errors: list[str] = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(docs_server + "examples/add_metapaths.html", wait_until="domcontentloaded")
    page.get_by_role("heading", name="Metapath Construction for Heterogeneous GNNs").wait_for()
    page.wait_for_function("document.querySelector('.md-content img').naturalWidth > 0")
    scheme = page.locator("body").get_attribute("data-md-color-scheme")
    assert scheme == ("city2graph-dark" if dark else "city2graph-light")
    assert page.locator('.md-content img[src^="data:image/png"]').count() == 0
    assert page.locator('script[type="text/x-mathjax-config"]').count() == 0
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth + 1")
    if width < 1000:
        page.locator('.md-header label[for="__drawer"]').click()
        assert page.locator("#__drawer").is_checked()
    assert not errors
    context.close()


@pytest.mark.parametrize("navigate_while_loading", [False, True])
def test_maths_after_delayed_load_and_instant_navigation(
    page: Page,
    docs_server: str,
    navigate_while_loading: bool,
) -> None:
    """Render real TeX after startup, including a page replaced during loading."""
    assert SITE
    html = Path(SITE, "index.html").read_text()
    from bs4 import BeautifulSoup  # noqa: PLC0415

    soup = BeautifulSoup(html, "html.parser")
    article = soup.select_one(".md-content__inner")
    assert article is not None
    article.clear()
    article.append(
        BeautifulSoup(
            '<h1>Maths smoke test</h1><span class="arithmatex">\\(x^2 + y^2\\)</span>',
            "html.parser",
        )
    )
    page.route(
        "**/latest/maths-smoke.html",
        lambda route: route.fulfill(
            content_type="text/html",
            body=str(soup),
        ),
    )
    errors: list[str] = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    requests: list[str] = []
    page.on("request", lambda request: requests.append(request.url))
    if navigate_while_loading:
        page.add_init_script("""(() => {
          const append = Element.prototype.append;
          Element.prototype.append = function(...nodes) {
            if (nodes.some(n => n.tagName === 'SCRIPT' && n.src.includes('mathjax@'))) {
              setTimeout(() => append.apply(this, nodes), 2000);
              return;
            }
            return append.apply(this, nodes);
          };
        })()""")
    page.goto(docs_server + "maths-smoke.html", wait_until="domcontentloaded")
    page.wait_for_function(
        "performance.getEntriesByType('resource').some(entry => entry.name.endsWith('/sitemap.xml'))"
    )
    page.evaluate("window.docsNavigationSentinel = true")
    if not navigate_while_loading:
        page.locator("mjx-container").wait_for(timeout=45000)
    page.locator('.md-tabs a[href$="installation.html"]').click()
    page.get_by_role("heading", name="Install City2Graph", exact=False).first.wait_for()
    page.go_back(wait_until="domcontentloaded")
    page.locator("mjx-container").wait_for(timeout=45000)
    assert page.evaluate("window.docsNavigationSentinel") is True
    assert len([url for url in requests if url.endswith("mathjax@4.1.3/tex-mml-chtml.js")]) == 1
    assert not errors


@pytest.mark.parametrize("scheme", ["light", "dark"])
def test_gtfs_flowchart_themes_mobile_and_navigation(
    page: Page,
    docs_server: str,
    scheme: str,
) -> None:
    """Render the generator decision flow across themes and instant navigation."""
    errors: list[str] = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    # Material renders Mermaid in a closed shadow root. Open it only in this test
    # so assertions can inspect the real SVG without altering its shadow styling.
    page.add_init_script("""(() => {
      const attach = Element.prototype.attachShadow;
      Element.prototype.attachShadow = function(options) {
        return attach.call(this, {...options, mode: 'open'});
      };
    })()""")
    page.emulate_media(color_scheme="dark" if scheme == "dark" else "light")
    page.goto(docs_server + "examples/creating_gtfs.html", wait_until="domcontentloaded")
    page.wait_for_function("typeof document$ !== 'undefined'")
    page.wait_for_function(
        "performance.getEntriesByType('resource').some(entry => entry.name.endsWith('/sitemap.xml'))"
    )
    assert page.locator("body").get_attribute("data-md-color-scheme") == f"city2graph-{scheme}"
    diagrams = page.locator(".mermaid svg")
    # The page has an overview flowchart first and the decision flow second.
    decision_flow = page.locator(".gtfs-flowchart").nth(1)
    diagram = decision_flow.locator(".mermaid svg")
    diagram.wait_for()
    assert "User value specified?" in (diagram.text_content() or "")
    assert "Use source value" in (diagram.text_content() or "")
    assert "Use default" in (diagram.text_content() or "")
    assert page.get_by_text("These are the only custom operating values", exact=False).is_visible()
    assert diagrams.count() == 2
    assert page.locator("article img").count() == 4
    for atlas in page.locator('article img[src$="synthetic_gtfs_world_isochrones.png"]').all():
        atlas.scroll_into_view_if_needed()
        assert atlas.evaluate(
            "async image => { await image.decode(); return image.naturalWidth === 4800; }"
        )
    figure = page.locator('article img[src$="synthetic_gtfs_osm_quickstart.png"]')
    figure.scroll_into_view_if_needed()
    assert figure.is_visible()
    figure.evaluate("image => image.decode()")
    assert figure.evaluate("image => image.naturalWidth > 1000")
    for width in (1280, 375):
        page.set_viewport_size({"width": width, "height": 900})
        diagram.scroll_into_view_if_needed()
        box = diagram.bounding_box()
        assert box
        assert min(box["width"], box["height"]) > 100
        wrapper = decision_flow.bounding_box()
        assert wrapper
        assert wrapper["width"] <= width
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    page.set_viewport_size({"width": 1280, "height": 900})
    page.evaluate("window.gtfsNavigationSentinel = true")
    page.locator('.md-tabs a[href$="installation.html"]').click()
    # Material's scroll tracking can retain a heading fragment during navigation.
    page.wait_for_url(
        lambda url: urlsplit(url).path.endswith("/installation.html"),
        wait_until="domcontentloaded",
    )
    page.locator("article h1").filter(has_text="Install City2Graph").wait_for()
    page.go_back(wait_until="domcontentloaded")
    page.wait_for_url(
        lambda url: urlsplit(url).path.endswith("/examples/creating_gtfs.html"),
        wait_until="domcontentloaded",
    )
    page.locator(".mermaid svg").first.wait_for()
    assert page.evaluate("window.gtfsNavigationSentinel") is True
    assert not errors


@pytest.mark.parametrize(
    ("filename", "image_path", "width"),
    [
        (
            "examples/creating_gtfs.html",
            "examples/synthetic_gtfs_world_isochrones_thumbnail.png",
            "1600",
        ),
        (
            "examples/morphological_graph_from_overturemaps.html",
            "examples/morphology_overture_graph.png",
            "1123",
        ),
        ("installation.html", "logos/social_preview_city2graph.png", "1280"),
    ],
)
def test_page_social_images(filename: str, image_path: str, width: str) -> None:
    """Use the selected figure for GTFS pages and preserve the site-wide fallback."""
    from bs4 import BeautifulSoup  # noqa: PLC0415

    assert SITE
    page = BeautifulSoup(Path(SITE, filename).read_text(), "html.parser")
    image_url = f"https://city2graph.net/latest/assets/{image_path}"
    for selector in ('meta[property="og:image"]', 'meta[name="twitter:image"]'):
        element = page.select_one(selector)
        assert element
        assert element.get("content") == image_url
    dimensions = page.select_one('meta[property="og:image:width"]')
    assert dimensions
    assert dimensions.get("content") == width


@pytest.mark.parametrize("width", [1280, 375])
def test_gtfs_introductory_maps_precede_configuration(
    page: Page, docs_server: str, width: int
) -> None:
    """Present the first map before readers reach configuration details."""
    page.set_viewport_size({"width": width, "height": 1000})
    page.goto(docs_server + "examples/creating_gtfs.html", wait_until="domcontentloaded")
    assert page.get_by_role("heading", name="Parameters you can set", exact=True).count() == 0
    assert "service.json" not in page.locator("article").inner_text()
    assert "json.loads" not in page.locator("article").inner_text()
    assert page.locator(".tabbed-set").count() == 0
    inspection = page.locator("h3#inspect-the-generated-feed")
    assert inspection.count() == 1
    assert not inspection.locator("xpath=ancestor::details").count()
    assert page.locator("h2#create-a-feed-from-your-own-tables").count() == 0
    assert (
        "Overture Maps is currently unsupported for GTFS generation"
        in page.locator("article").inner_text()
    )
    atlases = page.locator('article img[src$="synthetic_gtfs_world_isochrones.png"]')
    assert atlases.count() == 2
    assert atlases.first.evaluate(
        "image => Boolean(image.compareDocumentPosition(document.querySelector('#start-with-a-place')) & Node.DOCUMENT_POSITION_FOLLOWING)"
    )
    assert page.locator(".gtfs-flowchart").last.evaluate(
        "chart => Boolean(chart.compareDocumentPosition("
        "document.getElementById('5-override-only-the-necessary-fields')) & Node.DOCUMENT_POSITION_FOLLOWING)"
    )
    figure = page.locator('article img[src$="synthetic_gtfs_osm_quickstart.png"]')
    figure.scroll_into_view_if_needed()
    assert figure.is_visible()
    figure.evaluate("image => image.decode()")
    assert figure.evaluate("image => image.naturalWidth > 1000")
    assert figure.evaluate(
        "image => Boolean(image.compareDocumentPosition(document.querySelector('#generate-a-feed')) & Node.DOCUMENT_POSITION_FOLLOWING)"
    )
    assert not page.locator("article details[open]").count()
    isochrones = page.locator('article img[src$="synthetic_gtfs_tokyo_isochrones.png"]')
    isochrones.scroll_into_view_if_needed()
    isochrones.evaluate("image => image.decode()")
    assert isochrones.evaluate("image => image.naturalWidth > 1000")
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")


@pytest.mark.parametrize("width", [375, 1280])
def test_gtfs_reference_flow_and_details(page: Page, docs_server: str, width: int) -> None:
    """Keep the main flow visible and the detailed examples accessible."""
    page.add_init_script("""(() => {
      const attach = Element.prototype.attachShadow;
      Element.prototype.attachShadow = function(options) {
        return attach.call(this, {...options, mode: 'open'});
      };
    })()""")
    page.set_viewport_size({"width": width, "height": 1000})
    page.goto(docs_server + "api/gtfs_generation.html", wait_until="domcontentloaded")
    assert page.locator("article h2").count() == 4
    diagram = page.locator(".gtfs-flowchart .mermaid svg")
    diagram.wait_for()
    assert "User value" in (diagram.text_content() or "")
    assert "Usable source" in (diagram.text_content() or "")
    assert not page.locator("article details[open]").count()
    calendar = page.locator("details#windows-and-dates")
    calendar.locator("summary").click()
    assert calendar.locator("table").count() == 4
    assert calendar.locator("table").last.is_visible()
    assert "exception_type" in calendar.inner_text()
    calendar.locator("summary").click()
    structure = page.locator("details#gtfs-structure")
    structure.locator("summary").click()
    structure.locator(".mermaid svg").wait_for()
    assert "stop_times.txt" in structure.inner_text()
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")


def test_gtfs_tutorial_structured_data() -> None:
    """Publish valid article and FAQ markup that matches the visible questions."""
    import json  # noqa: PLC0415

    from bs4 import BeautifulSoup  # noqa: PLC0415

    assert SITE
    page = BeautifulSoup(Path(SITE, "examples/creating_gtfs.html").read_text(), "html.parser")
    blocks = [
        json.loads(tag.string or "") for tag in page.select('script[type="application/ld+json"]')
    ]
    by_type = {block["@type"]: block for block in blocks}
    assert {"BreadcrumbList", "TechArticle", "FAQPage"} <= by_type.keys()
    article = by_type["TechArticle"]
    assert article["headline"] == page.title.get_text()
    assert article["dateModified"] >= article["datePublished"]
    visible = page.select_one("article")
    assert visible
    visible_headings = {
        heading.get_text(strip=True).removesuffix("¶") for heading in visible.select("h3")
    }
    questions = [item["name"] for item in by_type["FAQPage"]["mainEntity"]]
    assert questions
    for question in questions:
        assert question in visible_headings
    description = page.select_one('meta[name="description"]')
    assert description
    assert 70 <= len(str(description.get("content"))) <= 160
