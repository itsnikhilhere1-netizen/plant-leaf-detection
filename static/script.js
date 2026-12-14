const leafImage = document.getElementById("leafImage");
const preview = document.getElementById("preview");
const message = document.getElementById("message");
const predictBtn = document.getElementById("predictBtn");

// Show the selected leaf image
leafImage.addEventListener("change", function () {
    const file = leafImage.files[0];

    message.textContent = "";
    message.className = "";

    if (!file) {
        return;
    }

    if (!file.type.startsWith("image/")) {
        message.className = "low";
        message.textContent = "Please select a valid image.";
        return;
    }

    const reader = new FileReader();

    reader.onload = function (event) {
        preview.src = event.target.result;
        preview.style.display = "block";
    };

    reader.readAsDataURL(file);
});

// Send the image to the Python backend
predictBtn.addEventListener("click", async function () {
    const file = leafImage.files[0];

    if (!file) {
        message.className = "low";
        message.textContent = "Please select a leaf image first.";
        return;
    }

    const formData = new FormData();
    formData.append("file", file);

    message.className = "";
    message.textContent = "Analysing leaf...";
    predictBtn.disabled = true;

    try {
        const response = await fetch("/predict", {
            method: "POST",
            body: formData
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.error || "Something went wrong.");
        }

        const conf = Number(data.confidence);

        if (conf >= 80) {
            message.className = "high";
        } else if (conf >= 60) {
            message.className = "medium";
        } else {
            message.className = "low";
        }

        message.textContent =
            data.plant + " - " + data.disease + " (" + conf + "% confidence)";

        if (conf < 60) {
            message.textContent += ". Low confidence, try a clearer photo.";
        }

    } catch (error) {
        message.className = "low";
        message.textContent = "Error: " + error.message;
    } finally {
        predictBtn.disabled = false;
    }
});