// 紹介動画の録画のときだけ画面に重ねる表示（アプリ本体には入れない）。
// - タップ位置: 指の位置を示す丸が動き、タップした所に波紋が広がる
// - 注目箇所: 枠で囲む
// テロップはここでは出さない（録画に焼き込まず、後から合成する）。
(() => {
    const CURSOR_SIZE = 34;

    function layer() {
        let el = document.getElementById("promo-layer");
        if (!el) {
            el = document.createElement("div");
            el.id = "promo-layer";
            el.style.cssText = "position:fixed;inset:0;pointer-events:none;z-index:2147483647;";
            document.documentElement.appendChild(el);
            const style = document.createElement("style");
            style.textContent = `
                #promo-cursor { position:fixed; width:${CURSOR_SIZE}px; height:${CURSOR_SIZE}px; margin:-${CURSOR_SIZE / 2}px 0 0 -${CURSOR_SIZE / 2}px;
                    border-radius:50%; background:rgba(30,30,30,0.35); border:3px solid #fff; box-shadow:0 0 0 2px rgba(0,0,0,0.35);
                    box-sizing:border-box; transition-property:left,top,transform; transition-timing-function:ease-in-out; }
                #promo-cursor.down { transform:scale(0.8); }
                .promo-ripple { position:fixed; width:20px; height:20px; margin:-10px 0 0 -10px; border-radius:50%;
                    border:4px solid #ff6d00; box-sizing:border-box; animation:promo-ripple 0.7s ease-out forwards; }
                @keyframes promo-ripple { from { transform:scale(0.6); opacity:1; } to { transform:scale(3.4); opacity:0; } }
                .promo-highlight { position:fixed; border:5px solid #ff3d00; border-radius:12px; box-sizing:border-box;
                    box-shadow:0 0 0 4px rgba(255,255,255,0.85), 0 0 18px 6px rgba(255,61,0,0.55);
                    opacity:0; transition:opacity 0.25s ease; }
                .promo-highlight.show { opacity:1; }`;
            el.appendChild(style);
        }
        return el;
    }

    function cursor() {
        let c = document.getElementById("promo-cursor");
        if (!c) {
            c = document.createElement("div");
            c.id = "promo-cursor";
            // ページを移っても、直前の位置から続けて動くようにする
            const saved = JSON.parse(sessionStorage.getItem("promo-cursor") || "null") || [window.innerWidth * 0.7, window.innerHeight * 0.75];
            c.style.left = `${saved[0]}px`;
            c.style.top = `${saved[1]}px`;
            layer().appendChild(c);
        }
        return c;
    }

    window.__promo = {
        show() { cursor(); },
        moveTo(x, y, ms) {
            const c = cursor();
            c.style.transitionDuration = `${ms}ms`;
            c.style.left = `${x}px`;
            c.style.top = `${y}px`;
            sessionStorage.setItem("promo-cursor", JSON.stringify([x, y]));
        },
        tap(x, y) {
            const c = cursor();
            c.classList.add("down");
            setTimeout(() => c.classList.remove("down"), 180);
            const r = document.createElement("div");
            r.className = "promo-ripple";
            r.style.left = `${x}px`;
            r.style.top = `${y}px`;
            layer().appendChild(r);
            setTimeout(() => r.remove(), 800);
        },
        highlight(x, y, w, h, ms, pad) {
            const box = document.createElement("div");
            box.className = "promo-highlight";
            box.style.left = `${x - pad}px`;
            box.style.top = `${y - pad}px`;
            box.style.width = `${w + pad * 2}px`;
            box.style.height = `${h + pad * 2}px`;
            layer().appendChild(box);
            requestAnimationFrame(() => box.classList.add("show"));
            setTimeout(() => { box.classList.remove("show"); setTimeout(() => box.remove(), 300); }, ms);
        },
    };
    if (document.readyState === "loading") {
        document.addEventListener("DOMContentLoaded", () => window.__promo.show());
    } else {
        window.__promo.show();
    }
})();
