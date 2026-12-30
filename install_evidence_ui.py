from pathlib import Path
import shutil


HTML_FILE = Path("voice_test.html")

BACKUP_FILE = Path(
    "voice_test_before_evidence.html"
)


MODULE = r"""

<style>

#evidencePanel {
    margin-top: 24px;
    margin-bottom: 35px;
}

.ev-layout {
    display: grid;
    grid-template-columns: 1.15fr 1fr;
    gap: 22px;
    margin-top: 20px;
}

.ev-image-container {
    background: #081323;
    border: 1px dashed #36577e;
    padding: 16px;
    border-radius: 18px;
}

.ev-upload {
    margin-bottom: 15px;
}

.ev-canvas {
    width: 100%;
    height: auto;
    border-radius: 12px;
    display: block;
    cursor: crosshair;
    touch-action: none;
}

.ev-help {
    color: #93a5bd;
    font-size: 13px;
    line-height: 1.6;
    margin: 12px 0;
}

.ev-fields {
    display: grid;
    gap: 14px;
}

.ev-fields input,
.ev-fields select {
    width: 100%;
}

.ev-result {
    margin-top: 22px;
    padding: 22px;
    border: 1px solid #294567;
    background: #09182b;
    border-radius: 20px;
}

.ev-values {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 12px;
    margin: 20px 0;
}

.ev-value-card {
    padding: 18px;
    background: #142a48;
    border-radius: 15px;
}

.ev-value-card small {
    color: #93a5bd;
    display: block;
    font-size: 12px;
    margin-bottom: 8px;
}

.ev-number {
    font-size: clamp(20px, 4vw, 32px);
    font-weight: 750;
    color: #80baff;
    overflow-wrap: anywhere;
}

.ev-check {
    display: flex;
    justify-content: space-between;
    gap: 15px;
    border-bottom: 1px solid #24364f;
    padding: 13px 0;
    font-size: 14px;
}

.ev-check-status {
    font-weight: 700;
}

.ev-match {
    color: #58deb1;
}

.ev-mismatch {
    color: #ff667e;
}

.ev-missing {
    color: #ffd36f;
}

.ev-decision {
    margin-top: 20px;
    padding: 18px;
    border-radius: 15px;
    font-weight: 700;
    line-height: 1.6;
}

.ev-decision.good {
    background: #113b30;
    color: #58deb1;
}

.ev-decision.warning {
    background: #3a2c1d;
    color: #ffd36f;
}

#evStatus {
    min-height: 24px;
}

@media (max-width: 800px) {

    .ev-layout {
        grid-template-columns: 1fr;
    }

    .ev-values {
        grid-template-columns: 1fr;
    }
}

</style>


<div class="container">

<section id="evidencePanel"
         class="panel"
         hidden>

    <div class="panel-heading">

        <h2>Evidence Verification</h2>

        <span class="status">
            HOG + SVM
        </span>

    </div>

    <p class="subtitle">

        Upload your meter photograph,
        select its numerical display,
        and compare it with the voice report.

    </p>


    <div class="ev-layout">

        <div class="ev-image-container">

            <label for="evFile">
                Meter photograph
            </label>

            <input id="evFile"
                   class="ev-upload"
                   type="file"
                   accept="image/jpeg,image/png">

            <canvas id="evCanvas"
                    class="ev-canvas"
                    hidden>
            </canvas>

            <p class="ev-help" id="evInstructions">

                Upload a JPEG or PNG image.
                Then drag a rectangle around
                the complete numerical display.

            </p>

            <button id="evClear"
                    class="btn secondary"
                    disabled>

                Reset selection

            </button>

        </div>


        <div class="ev-fields">

            <div>

                <label for="evDigits">

                    Number of visible digits

                </label>

                <input id="evDigits"
                       type="number"
                       min="1"
                       max="12"
                       value="6">

            </div>


            <div>

                <label for="evMeterId">

                    Meter ID visible in photograph

                </label>

                <input id="evMeterId"
                       placeholder="M-104 or unknown">

            </div>


            <div>

                <label for="evReading">

                    Manually observed meter reading

                </label>

                <input id="evReading"
                       inputmode="decimal"
                       placeholder="Include leading zeros and decimal">

                <p class="ev-help">

                    Enter what is actually visible
                    in the photo before running
                    the ML model.

                </p>

            </div>


            <div>

                <label for="evRegister">

                    Register visible in photograph

                </label>

                <select id="evRegister">

                    <option value="unknown">
                        Unknown
                    </option>

                    <option value="kwh">
                        Kilowatt hours
                    </option>

                </select>

            </div>


            <button id="evVerify"
                    class="btn primary"
                    disabled>

                Run AI verification

            </button>

            <div class="ev-help" id="evStatus">

                Waiting for photograph.

            </div>

        </div>

    </div>


    <div id="evResult"
         class="ev-result"
         hidden>

        <h2>Evidence Analysis</h2>

        <div class="ev-values">

            <div class="ev-value-card">

                <small>Worker-reported reading</small>

                <div id="evClaim"
                     class="ev-number">
                    —
                </div>

            </div>

            <div class="ev-value-card">

                <small>ML detected digits</small>

                <div id="evPrediction"
                     class="ev-number">
                    —
                </div>

            </div>

            <div class="ev-value-card">

                <small>Manually observed reading</small>

                <div id="evObserved"
                     class="ev-number">
                    —
                </div>

            </div>

        </div>

        <div id="evChecks"></div>

        <div id="evDecision"
             class="ev-decision">
        </div>

        <p class="ev-help">

            This assessment checks consistency.
            It does not independently establish
            photo authenticity, location,
            or worker misconduct.

        </p>

    </div>

</section>

</div>


<script>

(function () {

"use strict";


const ev = id =>
    document.getElementById(id);


const panel = ev("evidencePanel");

const canvas = ev("evCanvas");

const context = canvas.getContext("2d");


let photoImage = null;

let photoBase64 = null;

let selection = null;

let dragStart = null;

let pointerId = null;

let busy = false;

let fileGeneration = 0;


// ========================================
// BUTTON STATE
// ========================================

function updateButtons() {

    ev("evVerify").disabled = (

        busy ||

        !photoBase64 ||

        !selection ||

        phase !== "complete"
    );

    ev("evClear").disabled = (

        busy ||

        !selection
    );

    ev("evFile").disabled = busy;
}


// ========================================
// DRAW IMAGE AND SELECTED DISPLAY
// ========================================

function drawImage() {

    if (!photoImage) return;

    context.clearRect(
        0,
        0,
        canvas.width,
        canvas.height
    );

    context.drawImage(

        photoImage,

        0,

        0,

        canvas.width,

        canvas.height
    );

    if (!selection) return;

    const [x1, y1, x2, y2] = selection;

    context.fillStyle =
        "rgba(0, 0, 0, 0.48)";

    context.fillRect(
        0, 0,
        canvas.width,
        canvas.height
    );

    // Reveal selected image area.

    context.drawImage(

        photoImage,

        x1 * photoImage.naturalWidth / canvas.width,

        y1 * photoImage.naturalHeight / canvas.height,

        (x2 - x1) * photoImage.naturalWidth / canvas.width,

        (y2 - y1) * photoImage.naturalHeight / canvas.height,

        x1,

        y1,

        x2 - x1,

        y2 - y1
    );

    context.strokeStyle = "#54d8ff";

    context.lineWidth = 3;

    context.strokeRect(

        x1,

        y1,

        x2 - x1,

        y2 - y1
    );
}


// ========================================
// CONVERT POINTER TO CANVAS COORDINATES
// ========================================

function pointerPosition(event) {

    const rect = canvas.getBoundingClientRect();

    const x = (

        event.clientX - rect.left

    ) * canvas.width / rect.width;

    const y = (

        event.clientY - rect.top

    ) * canvas.height / rect.height;

    return [

        Math.max(
            0,
            Math.min(canvas.width, x)
        ),

        Math.max(
            0,
            Math.min(canvas.height, y)
        )
    ];
}


// ========================================
// MOUSE AND TOUCH CROP SELECTION
// ========================================

canvas.addEventListener(

    "pointerdown",

    event => {

        if (!photoImage || busy) return;

        if (pointerId !== null) return;

        event.preventDefault();

        pointerId = event.pointerId;

        canvas.setPointerCapture(pointerId);

        dragStart = pointerPosition(event);

        selection = null;

        ev("evResult").hidden = true;

        updateButtons();
    }
);


canvas.addEventListener(

    "pointermove",

    event => {

        if (

            !dragStart ||

            pointerId !== event.pointerId

        ) return;

        const current = pointerPosition(event);

        selection = [

            Math.min(dragStart[0], current[0]),

            Math.min(dragStart[1], current[1]),

            Math.max(dragStart[0], current[0]),

            Math.max(dragStart[1], current[1])
        ];

        drawImage();
    }
);


canvas.addEventListener(

    "pointerup",

    event => {

        if (

            !dragStart ||

            event.pointerId !== pointerId

        ) return;

        const current = pointerPosition(event);

        selection = [

            Math.min(dragStart[0], current[0]),

            Math.min(dragStart[1], current[1]),

            Math.max(dragStart[0], current[0]),

            Math.max(dragStart[1], current[1])
        ];

        dragStart = null;

        pointerId = null;

        if (

            selection[2] - selection[0] < 10 ||

            selection[3] - selection[1] < 10

        ) {

            selection = null;

            ev("evStatus").textContent =

                "Please select a larger display region.";

        } else {

            ev("evStatus").textContent =

                "Display selected. Ready for verification.";
        }

        drawImage();

        updateButtons();
    }
);


canvas.addEventListener(

    "pointercancel",

    () => {

        dragStart = null;

        pointerId = null;

        selection = null;

        drawImage();

        updateButtons();
    }
);


// ========================================
// RESET CROP
// ========================================

ev("evClear").addEventListener(

    "click",

    () => {

        selection = null;

        drawImage();

        ev("evResult").hidden = true;

        ev("evStatus").textContent =

            "Drag a new rectangle around the display.";

        updateButtons();
    }
);


// ========================================
// LOAD PHOTOGRAPH
// ========================================

ev("evFile").addEventListener(

    "change",

    async () => {

        const file = ev("evFile").files[0];

        if (!file) return;

        const token = ++fileGeneration;

        photoImage = null;

        photoBase64 = null;

        selection = null;

        canvas.hidden = true;

        ev("evResult").hidden = true;

        updateButtons();

        if (file.size > 8 * 1024 * 1024) {

            ev("evStatus").textContent =

                "Image is too large. Maximum size is 8 MB.";

            return;
        }

        try {

            const data = await new Promise(

                (resolve, reject) => {

                    const reader = new FileReader();

                    reader.onload = () =>

                        resolve(reader.result);

                    reader.onerror = reject;

                    reader.readAsDataURL(file);
                }
            );


            const image = await new Promise(

                (resolve, reject) => {

                    const loaded = new Image();

                    loaded.onload = () => resolve(loaded);

                    loaded.onerror = reject;

                    loaded.src = data;
                }
            );

            if (token !== fileGeneration) return;

            if (

                image.naturalWidth *

                image.naturalHeight >

                16000000

            ) {

                ev("evStatus").textContent =

                    "Image resolution is too large.";

                return;
            }

            photoImage = image;

            photoBase64 = data;

            const scale = Math.min(

                1,

                1000 / image.naturalWidth,

                750 / image.naturalHeight
            );

            canvas.width = Math.round(

                image.naturalWidth * scale
            );

            canvas.height = Math.round(

                image.naturalHeight * scale
            );

            canvas.hidden = false;

            drawImage();

            ev("evStatus").textContent =

                "Photograph loaded. Select the meter display.";

            updateButtons();

        } catch (error) {

            if (token !== fileGeneration) return;

            ev("evStatus").textContent =

                "Unable to load the image.";
        }
    }
);


// ========================================
// RETURN ROI IN ORIGINAL IMAGE PIXELS
// ========================================

function originalROI() {

    const scaleX =

        photoImage.naturalWidth / canvas.width;

    const scaleY =

        photoImage.naturalHeight / canvas.height;

    return [

        Math.max(
            0,
            Math.floor(selection[0] * scaleX)
        ),

        Math.max(
            0,
            Math.floor(selection[1] * scaleY)
        ),

        Math.min(
            photoImage.naturalWidth,
            Math.ceil(selection[2] * scaleX)
        ),

        Math.min(
            photoImage.naturalHeight,
            Math.ceil(selection[3] * scaleY)
        )
    ];
}


// ========================================
// DISPLAY BACKEND VERIFICATION
// ========================================

function renderVerification(result) {

    ev("evClaim").textContent =

        result.worker_claim?.reading ?? "Unknown";

    ev("evPrediction").textContent =

        result.computer_vision?.detected_digits ??

        "Unknown";

    ev("evObserved").textContent =

        result.human_confirmed_photo?.reading ??

        "Unknown";


    const names = {

        meter_identity:

            "Meter identity",

        reading_consistency:

            "Voice vs manual reading",

        register_consistency:

            "Register consistency",

        vision_prediction_consistency:

            "ML vs manually observed digits"
    };

    ev("evChecks").replaceChildren();


    for (

        const [key, value] of Object.entries(

            result.verification_checks || {}

        )

    ) {

        const row = document.createElement("div");

        row.className = "ev-check";

        const title = document.createElement("span");

        title.textContent = names[key] || key;

        const status = document.createElement("span");

        status.className =

            "ev-check-status ev-" + value;

        status.textContent = value.toUpperCase();

        row.appendChild(title);

        row.appendChild(status);

        ev("evChecks").appendChild(row);
    }


    const decision = ev("evDecision");

    decision.className =

        "ev-decision " +

        (

            result.decision === "evidence_match"

                ? "good"

                : "warning"
        );

    decision.textContent =

        result.decision.replaceAll("_", " ").toUpperCase()

        + " — " +

        result.message;

    ev("evResult").hidden = false;

    ev("evResult").scrollIntoView({

        behavior: "smooth",

        block: "nearest"
    });
}


// ========================================
// PHOTO API INTEGRATION
// ========================================

ev("evVerify").addEventListener(

    "click",

    async () => {

        if (

            busy ||

            !sessionId ||

            !photoBase64 ||

            !selection ||

            phase !== "complete"

        ) return;

        const digits = Number(

            ev("evDigits").value
        );

        if (

            !Number.isInteger(digits) ||

            digits < 1 ||

            digits > 12

        ) {

            ev("evStatus").textContent =

                "Digit count must be between 1 and 12.";

            return;
        }


        const token = generation;

        const reportSession = sessionId;

        const payload = {

            session_id: reportSession,

            photo_base64: photoBase64,

            digit_count: digits,

            roi: originalROI(),

            photo_meter_id:

                ev("evMeterId").value.trim()

                || "unknown",

            photo_reading:

                ev("evReading").value.trim(),

            photo_register:

                ev("evRegister").value
        };


        busy = true;

        updateButtons();

        ev("evResult").hidden = true;

        ev("evVerify").textContent =

            "Running vision model...";

        ev("evStatus").textContent =

            "Extracting digits and comparing evidence...";


        try {

            const response = await fetch(

                "/api/call/photo",

                {

                    method: "POST",

                    headers: {

                        "Content-Type": "application/json"
                    },

                    body: JSON.stringify(payload)
                }
            );

            const result = await response.json();

            if (!response.ok) {

                throw new Error(

                    result.error || "Verification failed."
                );
            }

            if (

                token !== generation ||

                sessionId !== reportSession

            ) return;

            renderVerification(

                result.verification
            );


            if (result.report) {

                showReport(result.report);

                const subtitle = document.querySelector(

                    "#reportPanel .subtitle"
                );

                if (subtitle) {

                    subtitle.textContent =

                        "Photo evidence processed. Expert review remains pending.";
                }
            }


            ev("evStatus").textContent =

                "Evidence analysis completed and saved.";


        } catch (error) {

            if (token !== generation) return;

            ev("evStatus").textContent =

                error.message;

        } finally {

            if (token === generation) {

                busy = false;

                ev("evVerify").textContent =

                    "Run AI verification";

                updateButtons();
            }
        }
    }
);


// ========================================
// RESET BETWEEN CALLS
// ========================================

function resetEvidence() {

    fileGeneration++;

    busy = false;

    photoImage = null;

    photoBase64 = null;

    selection = null;

    dragStart = null;

    pointerId = null;

    canvas.hidden = true;

    ev("evFile").value = "";

    ev("evMeterId").value = "";

    ev("evReading").value = "";

    ev("evDigits").value = "6";

    ev("evRegister").value = "unknown";

    ev("evResult").hidden = true;

    ev("evVerify").textContent =

        "Run AI verification";

    ev("evStatus").textContent =

        "Waiting for photograph.";

    panel.hidden = true;

    const subtitle = document.querySelector(

        "#reportPanel .subtitle"
    );

    if (subtitle) {

        subtitle.textContent =

            "Worker-reported information. Photo evidence verification is pending.";
    }

    updateButtons();
}


// ========================================
// CONNECT WITH EXISTING CALL REPORTER
// ========================================

const existingSetPhase = setPhase;


setPhase = function(next, message = "") {

    existingSetPhase(next, message);


    if (next === "connecting") {

        resetEvidence();
    }


    if (next === "complete") {

        panel.hidden = false;

        updateButtons();

        requestAnimationFrame(() => {

            panel.scrollIntoView({

                behavior: "smooth",

                block: "start"
            });
        });
    }


    if (next === "ended") {

        panel.hidden = true;
    }
};

updateButtons();

})();

</script>

"""


def main():

    print("\nFIELDDNA EVIDENCE UI INSTALLER")

    print("=" * 50)

    if not HTML_FILE.is_file():

        raise FileNotFoundError(
            "voice_test.html not found."
        )

    source = HTML_FILE.read_text(
        encoding="utf-8"
    )

    if 'id="evidencePanel"' in source:

        print("Evidence UI already integrated.")
        return

    required_markers = [

        "function setPhase(",

        "function showReport(",

        "CACHED_AUDIO",

        "</body>"
    ]

    for marker in required_markers:

        if marker not in source:

            raise RuntimeError(
                "HTML version mismatch: " + marker
            )

    if not BACKUP_FILE.exists():

        shutil.copy2(
            HTML_FILE,
            BACKUP_FILE
        )

    updated = source.replace(

        "</body>",

        MODULE + "\n</body>",

        1
    )

    temporary = HTML_FILE.with_suffix(".tmp")

    temporary.write_text(

        updated,

        encoding="utf-8"
    )

    temporary.replace(HTML_FILE)

    print("\nINSTALLATION COMPLETE")

    print("Voice engine preserved.")

    print("Photo upload added.")

    print("Mouse and touch crop selection added.")

    print("Evidence API connected.")

    print("Verification result panel added.")

    print("\nBackup:", BACKUP_FILE)


if __name__ == "__main__":

    main()