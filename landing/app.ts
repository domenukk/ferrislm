const CLI_INSTALL_COMMAND = "cargo install flm-cli && flm chat";
const COPY_CLI_BTN_ID = "copyCliBtn";
const COPY_BTN_TEXT_ID = "copyBtnText";
const LABEL_COPY = "Copy";
const LABEL_COPIED = "Copied";
const LABEL_COPY_FAILED = "Copy failed";
const COPY_FEEDBACK_DURATION_MS = 1800;

const STAGE_ID = "ferrisStage";
const PUPILS_ID = "ferrisPupils";
const TOAST_ID = "specimenToast";
const HERO_SPECIMEN_ID = "heroSpecimen";

const PUPIL_CENTER_Y_RATIO = 0.46;
const MAX_PUPIL_MOVE_X = 9.0;
const MAX_PUPIL_MOVE_Y = 5.5;
const PUPIL_FALLOFF_DISTANCE_PX = 280;
const TILT_FALLOFF_DISTANCE_PX = 600;
const MAX_TILT_DEG = 4.5;
const STAGE_PERSPECTIVE_PX = 700;

const SNIP_ACTIVE_CLASS = "snip-active";
const TOAST_VISIBLE_CLASS = "show";
const TOAST_VISIBLE_DURATION_MS = 1400;
const SNIP_ACTIVE_DURATION_MS = 700;

const MASCOT_GREETINGS: readonly string[] = [
  "Ready to chat",
  "Local & private",
  "Tools sandboxed",
  "Happy coding",
];

const LANDING_SUBDIR_MARKER = "/landing";
const RELATIVE_APP_HREF_FROM_SUBDIR = "../index.html";
const RELATIVE_APP_HREF_FROM_ROOT = "./app/index.html";
const WEB_LAUNCH_LINK_IDS: readonly string[] = ["launchWebBtn", "launchWasmChip", "footerWebBtn"];

// 1. Copy CLI Installation Command
function copyCargoCommand(): void {
  navigator.clipboard
    .writeText(CLI_INSTALL_COMMAND)
    .then(() => {
      const btnText = document.getElementById(COPY_BTN_TEXT_ID);
      if (btnText) {
        btnText.innerText = LABEL_COPIED;
        setTimeout(() => {
          btnText.innerText = LABEL_COPY;
        }, COPY_FEEDBACK_DURATION_MS);
      }
    })
    .catch((err: unknown) => {
      console.error("Failed to copy CLI command to clipboard:", err);
      const btnText = document.getElementById(COPY_BTN_TEXT_ID);
      if (btnText) {
        btnText.innerText = LABEL_COPY_FAILED;
        setTimeout(() => {
          btnText.innerText = LABEL_COPY;
        }, COPY_FEEDBACK_DURATION_MS);
      }
    });
}

// 2. Interactive Ferris Mascot: Pupil Cursor Tracking, 3D Tilt & Snip Click
(function (): void {
  const copyCliBtn = document.getElementById(COPY_CLI_BTN_ID);
  if (copyCliBtn) {
    copyCliBtn.addEventListener("click", copyCargoCommand);
  }

  // Automatically resolve the compiled Flutter Web App path whether hosted at:
  // - `/landing/` inside `flutter build web` (`../index.html`)
  // - `/` root on GitHub Pages (`./app/index.html`)
  const isInsideLandingSubdir = window.location.pathname.includes(LANDING_SUBDIR_MARKER);
  const resolvedWebAppHref = isInsideLandingSubdir
    ? RELATIVE_APP_HREF_FROM_SUBDIR
    : RELATIVE_APP_HREF_FROM_ROOT;
  for (const id of WEB_LAUNCH_LINK_IDS) {
    const el = document.getElementById(id);
    if (el) {
      el.setAttribute("href", resolvedWebAppHref);
    }
  }

  const stage = document.getElementById(STAGE_ID);
  const pupils = document.getElementById(PUPILS_ID);
  const toast = document.getElementById(TOAST_ID);
  const heroSpecimen = document.getElementById(HERO_SPECIMEN_ID);

  if (!stage || !pupils) {
    return;
  }

  let toastTimer: ReturnType<typeof setTimeout> | null = null;

  function handleMouseMove(e: MouseEvent): void {
    if (!stage || !pupils) {
      return;
    }
    const rect = stage.getBoundingClientRect();
    const centerX = rect.left + rect.width / 2;
    const centerY = rect.top + rect.height * PUPIL_CENTER_Y_RATIO;

    const deltaX = e.clientX - centerX;
    const deltaY = e.clientY - centerY;
    const dist = Math.hypot(deltaX, deltaY);

    const scale = dist > 0 ? Math.min(1, dist / PUPIL_FALLOFF_DISTANCE_PX) : 0;
    const normX = dist > 0 ? deltaX / dist : 0;
    const normY = dist > 0 ? deltaY / dist : 0;

    const moveX = normX * MAX_PUPIL_MOVE_X * scale;
    const moveY = normY * MAX_PUPIL_MOVE_Y * scale;

    pupils.style.transform = `translate(${moveX.toFixed(2)}px, ${moveY.toFixed(2)}px)`;

    if (dist < TILT_FALLOFF_DISTANCE_PX) {
      const tiltX = (-(deltaY / TILT_FALLOFF_DISTANCE_PX) * MAX_TILT_DEG).toFixed(2);
      const tiltY = ((deltaX / TILT_FALLOFF_DISTANCE_PX) * MAX_TILT_DEG).toFixed(2);
      stage.style.transform = `perspective(${STAGE_PERSPECTIVE_PX}px) rotateX(${tiltX}deg) rotateY(${tiltY}deg)`;
    }
  }

  function handleMouseLeave(): void {
    if (!pupils || !stage) {
      return;
    }
    pupils.style.transform = "translate(0px, 0px)";
    stage.style.transform = `perspective(${STAGE_PERSPECTIVE_PX}px) rotateX(0deg) rotateY(0deg)`;
  }

  window.addEventListener("mousemove", handleMouseMove, { passive: true });
  if (heroSpecimen) {
    heroSpecimen.addEventListener("mouseleave", handleMouseLeave);
  }

  // Click / Tap: Celebratory Claw Snip & Greeting Toast
  let greetingIndex = 0;
  stage.addEventListener("click", () => {
    stage.classList.remove(SNIP_ACTIVE_CLASS);
    void stage.offsetWidth; // Force CSS reflow to re-trigger keyframe animation
    stage.classList.add(SNIP_ACTIVE_CLASS);

    if (toast) {
      toast.innerText = MASCOT_GREETINGS[greetingIndex % MASCOT_GREETINGS.length];
      greetingIndex += 1;
      toast.classList.add(TOAST_VISIBLE_CLASS);
      if (toastTimer !== null) {
        clearTimeout(toastTimer);
      }
      toastTimer = setTimeout(() => {
        toast.classList.remove(TOAST_VISIBLE_CLASS);
      }, TOAST_VISIBLE_DURATION_MS);
    }

    setTimeout(() => {
      stage.classList.remove(SNIP_ACTIVE_CLASS);
    }, SNIP_ACTIVE_DURATION_MS);
  });
})();
