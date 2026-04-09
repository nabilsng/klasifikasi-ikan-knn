document.addEventListener("DOMContentLoaded", function () {
    const imageInput = document.getElementById("image");
    const previewImage = document.getElementById("previewImage");
    const previewPlaceholder = document.getElementById("previewPlaceholder");
    const uploadForm = document.getElementById("uploadForm");
    const submitBtn = document.getElementById("submitBtn");
    const loadingSpinner = document.getElementById("loadingSpinner");

    if (imageInput && previewImage && previewPlaceholder) {
        imageInput.addEventListener("change", function (event) {
            const file = event.target.files[0];

            if (!file) {
                previewImage.src = "";
                previewImage.classList.add("d-none");
                previewPlaceholder.classList.remove("d-none");
                return;
            }

            const reader = new FileReader();
            reader.onload = function (e) {
                previewImage.src = e.target.result;
                previewImage.classList.remove("d-none");
                previewPlaceholder.classList.add("d-none");
            };
            reader.readAsDataURL(file);
        });
    }

    if (uploadForm && submitBtn && loadingSpinner) {
        uploadForm.addEventListener("submit", function () {
            submitBtn.setAttribute("disabled", "true");
            loadingSpinner.classList.remove("d-none");
        });
    }

    const revealElements = document.querySelectorAll(".reveal-on-scroll");

    if (revealElements.length > 0) {
        const observer = new IntersectionObserver((entries) => {
            entries.forEach((entry) => {
                if (entry.isIntersecting) {
                    entry.target.classList.add("active");
                }
            });
        }, {
            threshold: 0.15
        });

        revealElements.forEach((el) => observer.observe(el));
    }

    const navLinks = document.querySelectorAll("#mainNavbar .nav-link");
    const navbarCollapse = document.getElementById("mainNavbar");

    if (navLinks.length > 0 && navbarCollapse) {
        navLinks.forEach((link) => {
            link.addEventListener("click", function () {
                if (window.innerWidth < 992 && navbarCollapse.classList.contains("show")) {
                    const bsCollapse = bootstrap.Collapse.getOrCreateInstance(navbarCollapse);
                    bsCollapse.hide();
                }
            });
        });
    }
});