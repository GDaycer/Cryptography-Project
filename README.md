# Cryptography-Project

Secure Video Share System (COM0430 school project): hides a password-encrypted text message inside a video so it survives compression. Python + Streamlit.

## Requirements

- **Python 3.11 to 3.14** ([python.org](https://www.python.org/downloads/)). On Windows, tick "Add Python to PATH" in the installer. On a Mac, macOS 15 or newer is needed.
- **Git** ([git-scm.com](https://git-scm.com/)), or download the code as a ZIP instead (see below).

ffmpeg does not need a separate install: it comes with the `imageio-ffmpeg` package.

## Setup

1. Get the code, either by cloning it:

   ```
   git clone https://github.com/GDaycer/Cryptography-Project.git
   cd Cryptography-Project
   ```

   or with **Code → Download ZIP** on GitHub. Extract the ZIP first (right-click → Extract All on Windows), then `cd` into the folder that contains `app.py`.

2. Create a virtual environment and install the requirements (first time only; the download is a few hundred MB):

   ```
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```

   On macOS or Linux, activate with `source .venv/bin/activate` instead. If PowerShell says running scripts is disabled, use Command Prompt or run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.

3. Start the app:

   ```
   streamlit run app.py
   ```

   It opens in the browser.

Next time, only activate the venv (`.venv\Scripts\activate`) and run `streamlit run app.py`. After pulling new changes, run `pip install -r requirements.txt` again in case the requirements changed.

The library versions in `requirements.txt` are pinned to the exact versions the tests passed with, so every computer installs the same ones.

## Usage

- **Encrypt:** upload a video, type the message and a password, choose the cipher and robustness level, and download the stego `.avi`.
- **Decrypt:** upload the stego `.avi` and enter the password.
- **Tests:** runs the test scenarios a–h on built-in sample clips (no video of your own needed) or on an uploaded video. Test h checks the generated keys for uniqueness, unpredictability and randomness (NIST SP 800-22 statistical tests). Results are saved to `results/` as CSV and PNG.

Share the stego `.avi` as a file (cloud drive, USB stick). Messaging apps and video sites re-compress video: a Standard-level message does not survive that, and a Robust-level message only survives mild re-encoding (H.264 up to CRF 23).

## Tests

```
pytest
```
