/* Supplement the theme's navigation headings and horizontally scrolling examples. */
function prepareManual() {
    const root = document.documentElement;
    const previews = document.querySelectorAll("picture source[data-scheme]");
    const films = Array.from(document.querySelectorAll("video[data-preview]"),
        video => ({ video, poster: video.poster }));
    if (previews.length || films.length) {
        const syncPreviews = () => {
            const theme = root.classList.contains("dark") ? "dark" : "light";
            for (const source of previews) {
                source.media = source.dataset.scheme === theme ? "all" : "not all";
            }
            for (const { video, poster } of films) {
                video.poster = video.dataset.scheme === theme ? video.dataset.preview : poster;
            }
        };
        syncPreviews();
        new MutationObserver(syncPreviews).observe(root, {
            attributes: true, attributeFilter: ["class"],
        });
    }

    for (const heading of document.querySelectorAll('.toctree-wrapper > [role="heading"]:not([aria-level])')) {
        const section = heading.closest("section");
        const title = section?.querySelector(":scope > :is(h1,h2,h3,h4,h5,h6)");
        heading.setAttribute("aria-level", title ? Number(title.tagName[1]) + 1 : 2);
    }

    // Only put a region in the tab order while the reader needs to scroll it.
    function updateFocus(element) {
        const overflow = window.getComputedStyle(element).overflowX;
        const scrollable = (overflow === "auto" || overflow === "scroll")
            && element.scrollWidth > element.clientWidth + 1;
        if (scrollable && !element.hasAttribute("tabindex")) {
            element.tabIndex = 0;
            element.dataset.scrollFocus = "true";
        } else if (!scrollable && element.dataset.scrollFocus === "true") {
            element.removeAttribute("tabindex");
            delete element.dataset.scrollFocus;
        }
    }

    const regions = document.querySelectorAll("article :is(pre,.highlight,.math,.table-wrapper,.output_area,.literal-block-wrapper)");
    const updateAll = () => regions.forEach(updateFocus);
    updateAll();
    document.fonts?.ready.then(updateAll);
    if ("ResizeObserver" in window) {
        const observer = new ResizeObserver(entries => {
            for (const entry of entries) updateFocus(entry.target);
        });
        regions.forEach(region => observer.observe(region));
    } else {
        window.addEventListener("resize", updateAll);
    }
}

if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", prepareManual, { once: true });
} else {
    prepareManual();
}

/* Count scientific actions by kind. Search terms and citation text stay on the page. */
document.addEventListener("click", (event) => {
    const link = event.target.closest("a, button");
    if (!link || typeof window.antics?.event !== "function") return;
    if (link.closest(".ookcite-card, .ookcite-widget, .ookcite-bib-block")) {
        if (link.matches("[download], [data-ook-export]")) {
            window.antics.event("Export references");
        } else if (link.matches("[data-ook-copy-text], [data-ook-copy-bib], [data-ook-copy-apa]")) {
            window.antics.event("Copy reference");
        }
    } else if (link.pathname?.endsWith(".pdf")) {
        window.antics.event("Open PDF");
    } else if (link.closest("figure") && link.querySelector("img")) {
        window.antics.event("Inspect figure");
    }
}, {capture: true});

/* Keep the source link usable offline and when GitHub limits requests. */
async function showRepositoryStats() {
    const label = document.querySelector("[data-repository]");
    if (!label || !navigator.onLine) return;
    const project = label.dataset.repository;
    const key = "stats/" + project;
    try {
        let data = JSON.parse(sessionStorage.getItem(key));
        if (!data) {
            const response = await fetch("https://api.github.com/repos/" + project);
            if (!response.ok) return;
            const { stargazers_count: stars, forks_count: forks } = await response.json();
            data = { stars, forks };
        }
        if (![data.stars, data.forks].every(Number.isInteger)) return;
        const count = (n, kind) => n + " " + kind + (n === 1 ? "" : "s");
        label.textContent = count(data.stars, "star") + " · " + count(data.forks, "fork");
        sessionStorage.setItem(key, JSON.stringify(data));
    } catch {
        // The static label also covers browsers with storage disabled.
    }
}

if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", showRepositoryStats, { once: true });
} else {
    showRepositoryStats();
}
