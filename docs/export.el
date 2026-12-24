;; Batch export org-mode files to RST for Sphinx.
;; Usage (cwd = docs/): emacs --batch --load export.el
(require 'package)
(add-to-list 'package-archives '("melpa" . "https://melpa.org/packages/") t)
(package-initialize)

(unless (package-installed-p 'ox-rst)
  (package-refresh-contents)
  (package-install 'ox-rst))

(require 'ox-rst)
(require 'ox-publish)

;; ox-rst 2025-04 needs org-element-type-p (Org 9.7+). Ubuntu emacs-nox is 29/9.6.
(require 'org-element)
(unless (fboundp 'org-element-type-p)
  (defun org-element-type-p (node types)
    (memq (org-element-type node)
          (if (listp types) types (list types)))))

;; Resolve links against Sphinx's document names, including pages from MyST.
;; A relative .rst hyperlink points at an unpublished intermediate file.
(defun manual-rst-link (original link description info)
  (let ((path (org-element-property :path link)))
    (if (and (equal (org-element-property :type link) "file")
             (equal (file-name-extension path) "org")
             (not (org-element-property :search-option link)))
        (let ((doc (file-name-sans-extension path)))
          (if (org-string-nw-p description)
              (format ":doc:`%s <%s>`" description doc)
            (format ":doc:`%s`" doc)))
      (funcall original link description info))))

(advice-add 'org-rst-link :around #'manual-rst-link)

(setq org-export-with-section-numbers nil)
(setq org-export-with-toc nil)
(setq org-export-with-author nil)
(setq org-export-with-timestamps nil)
(setq org-rst-headline-underline ?-)

(setq org-publish-project-alist
      '(("rgpycrumbs-rst"
         :base-directory "./orgmode/"
         :base-extension "org"
         :publishing-directory "./source/"
         :publishing-function org-rst-publish-to-rst
         :recursive t
         :headline-levels 4
         :with-toc nil
         :section-numbers nil
         :with-author nil)))

(org-publish "rgpycrumbs-rst" t)

;; A standalone error page keeps its links and styles at any request depth.
(require 'ox-html)
(let* ((root (file-name-directory load-file-name))
       (target (expand-file-name "source/404.html" root)))
  (with-current-buffer (find-file-noselect (expand-file-name "404.org" root))
    (org-export-to-file 'html target nil nil nil nil)
    (kill-buffer)))
