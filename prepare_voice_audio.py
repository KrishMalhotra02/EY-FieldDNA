import re
import io
import json
import base64
import shutil

from pathlib import Path
from gtts import gTTS


HTML_FILE = Path("voice_test.html")
BACKUP_FILE = Path("voice_test_backup.html")

LANGUAGES = {
    "en": "en",
    "hi": "hi",
    "bho": "hi",
    "mr": "mr",
    "ta": "ta",
    "te": "te"
}


def main():

    print("\nFIELDDNA MULTILINGUAL VOICE ENGINE")
    print("=" * 50)

    if not HTML_FILE.exists():

        raise FileNotFoundError(
            "voice_test.html not found."
        )

    source = HTML_FILE.read_text(
        encoding="utf-8"
    )

    if "const CACHED_AUDIO =" in source:

        print("Cached voices already integrated.")
        return

    match = re.search(
        r"const PROMPTS\s*=\s*\{(.*?)\n\};",
        source,
        re.DOTALL
    )

    if not match:

        raise RuntimeError(
            "Could not locate the existing question bank."
        )

    question_bank = match.group(1)

    prompts = re.findall(
        r'^\s*(en|hi|bho|mr|ta|te):\s*'
        r'("(?:\\.|[^"\\])*")',
        question_bank,
        re.MULTILINE
    )

    if not prompts:

        raise RuntimeError(
            "No multilingual prompts found."
        )

    print(f"Found {len(prompts)} voice prompts.")

    required_functions = [
        "function cancelSpeech() {",
        "async function speakQuestion(text, token) {",
        "function updateVoiceAvailability() {"
    ]

    for function in required_functions:

        if function not in source:

            raise RuntimeError(
                "HTML version mismatch: " + function
            )

    audio_cache = {
        lang: {}
        for lang in LANGUAGES
    }

    for index, (language, encoded_text) in enumerate(
        prompts,
        start=1
    ):

        text = json.loads(encoded_text)

        print(
            f"[{index}/{len(prompts)}] "
            f"Generating {language} audio..."
        )

        if text in audio_cache[language]:

            continue

        speech = gTTS(
            text=text,
            lang=LANGUAGES[language],
            slow=False,
            timeout=30
        )

        audio = io.BytesIO()

        speech.write_to_fp(audio)

        encoded = base64.b64encode(
            audio.getvalue()
        ).decode("ascii")

        audio_cache[language][text] = encoded

    for language in LANGUAGES:

        if not audio_cache[language]:

            raise RuntimeError(
                f"No audio generated for {language}"
            )

    source = source.replace(
        "function cancelSpeech() {",
        "function browserCancelSpeech() {",
        1
    )

    source = source.replace(
        "async function speakQuestion(text, token) {",
        "async function browserSpeakQuestion(text, token) {",
        1
    )

    source = source.replace(
        "function updateVoiceAvailability() {",
        "function browserUpdateVoiceAvailability() {",
        1
    )

    javascript = """
const CACHED_AUDIO = AUDIO_PLACEHOLDER;

let cachedAudio = null;
let cachedFinish = null;


function cancelSpeech() {

    if (cachedFinish) {

        cachedFinish(false);
    }

    if (cachedAudio) {

        cachedAudio.pause();
        cachedAudio = null;
    }

    browserCancelSpeech();
}


function updateVoiceAvailability() {

    const locale = $("language").value;
    const key = LANGUAGES[locale].key;

    if (CACHED_AUDIO[key]) {

        $("voiceNote").textContent =
            key === "bho"
                ? "Cached Bhojpuri prompts using Hindi voice and recognition fallback."
                : "Cached AI voice ready. Browser voice installation not required.";

    } else {

        browserUpdateVoiceAvailability();
    }
}


async function speakQuestion(text, token) {

    if (!active || token !== generation) {

        return false;
    }

    const key = LANGUAGES[currentLocale].key;

    const encoded = CACHED_AUDIO[key]?.[text];

    if (!encoded) {

        return browserSpeakQuestion(text, token);
    }

    cancelSpeech();

    setPhase("speaking");

    const success = await new Promise(resolve => {

        const audio = new Audio(
            "data:audio/mpeg;base64," + encoded
        );

        cachedAudio = audio;

        audio.playbackRate = Number(
            $("speed").value || 1.18
        );

        audio.volume = 1;

        audio.preservesPitch = true;

        let completed = false;

        let timeout = null;

        function finish(result) {

            if (completed) return;

            completed = true;

            clearTimeout(timeout);

            audio.pause();

            if (cachedAudio === audio) {

                cachedAudio = null;
            }

            if (cachedFinish === finish) {

                cachedFinish = null;
            }

            resolve(result);
        }

        cachedFinish = finish;

        audio.onended = () => finish(true);

        audio.onerror = () => finish(false);

        timeout = setTimeout(() => {

            finish(false);

        }, 60000);

        audio.play().catch(error => {

            console.error(
                "Cached audio playback error:",
                error
            );

            finish(false);
        });

    });

    if (
        !success &&
        active &&
        token === generation
    ) {

        return browserSpeakQuestion(text, token);
    }

    return success;
}

"""

    javascript = javascript.replace(
        "AUDIO_PLACEHOLDER",
        json.dumps(
            audio_cache,
            ensure_ascii=False
        )
    )

    source = source.replace(
        "const PROMPTS = {",
        javascript + "\nconst PROMPTS = {",
        1
    )

    if not BACKUP_FILE.exists():

        shutil.copy2(
            HTML_FILE,
            BACKUP_FILE
        )

    temporary = HTML_FILE.with_suffix(".tmp")

    temporary.write_text(
        source,
        encoding="utf-8"
    )

    temporary.replace(HTML_FILE)

    print("\n" + "=" * 50)
    print("VOICE ENGINE SETUP COMPLETE")
    print("=" * 50)

    for language, clips in audio_cache.items():

        print(
            f"{language}: {len(clips)} audio clips"
        )

    print("\nUpdated:", HTML_FILE)
    print("Backup:", BACKUP_FILE)
    print("Regional question audio is now embedded.")


if __name__ == "__main__":

    main()