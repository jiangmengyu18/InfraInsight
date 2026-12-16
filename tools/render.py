"""Render local Mermaid sources to portable SVG, using Playwright and Chrome."""
import hashlib
import sys
from pathlib import Path
from playwright.sync_api import sync_playwright

root = Path(__file__).resolve().parents[1]
bundle = Path(sys.argv[1])
expected = 'd0830a6c05546e9edb8fe20a8f545f3e0dc7c4c3134d584bad9c13a99d7a71e0'
if hashlib.sha256(bundle.read_bytes()).hexdigest() != expected:
    raise ValueError("Expected mermaid@11.12.2 dist/mermaid.min.js")
with sync_playwright() as pw:
    browser = pw.chromium.launch(channel="chrome") if len(sys.argv) < 3 else pw.chromium.launch(executable_path=sys.argv[2])
    page = browser.new_page()
    page.add_script_tag(path=str(bundle.resolve()))
    page.evaluate("""mermaid.initialize({startOnLoad:false,theme:'base',securityLevel:'strict',
        deterministicIds:true,deterministicIDSeed:'infra',htmlLabels:false,
        themeVariables:{fontFamily:'Arial, sans-serif',fontSize:'16px',primaryColor:'#edf4ff',
        primaryTextColor:'#14335a',primaryBorderColor:'#709cd2',lineColor:'#597494',
        clusterBkg:'#f8fbff',clusterBorder:'#bfd5ee',edgeLabelBackground:'#fff'},
        flowchart:{htmlLabels:false,useMaxWidth:false,curve:'basis',nodeSpacing:30,rankSpacing:40,padding:12}})""")
    for src in sorted((root / 'assets/graphs').glob('*.mmd')):
        code = src.read_text(encoding='utf8')
        svg = page.evaluate("""async ([code,id]) => (await mermaid.render(id,code)).svg""",
                            [code, src.stem.replace('-', '')])
        if 'syntax error' in svg.lower() or 'foreignObject' in svg:
            raise ValueError(src)
        digest = hashlib.sha256(code.encode()).hexdigest()
        src.with_suffix('.svg').write_text(f'<!-- {digest} -->\n'+svg, encoding='utf8')
        print(src.stem, len(svg))
    browser.close()
