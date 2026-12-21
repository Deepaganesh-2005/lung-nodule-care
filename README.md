# Lung Nodule Care | Local Windows edition

This academic prototype supports CT image review and appointment management. It has no clinical validation. A qualified doctor must review the original imaging and make the final medical decision.

## Open the application

On the configured computer, open **Start Portal.cmd** in the project folder and visit http://127.0.0.1:5000/ once the terminal shows the address. Keep the window open. **Stop Portal.cmd** closes the local web server and its private database. It leaves any separate Ollama process alone.

Use your existing account. Choose **Create an account** for a new patient. Staff accounts are managed separately. **Account** shows notifications and allows a password change. Sign-out and password changes invalidate previous sessions for the account. No passwords are included in this guide.

If you need your own administrator account, open **Add Administrator.cmd** after the first install and choose a new email and password. It creates a separate administrator and preserves existing accounts. Only trusted operators should have Windows access to this folder. Use an administrator you control to disable obsolete demo accounts.

## Fresh setup

1. Use 64-bit Windows and 64-bit Python 3.10 with the python command on PATH. Extract the complete release to a writable local folder. The configured project and the ZIP are independent copies. Stop one before starting the other because they use identical ports.
2. For live text generation, use the local Ollama installation with the model named medgemma:latest. The launcher checks the local service and tries to start it if needed. Run **ollama list** to see installed models. This release does not redistribute Ollama or the MedGemma weights. For another local model alias set OLLAMA_MODEL before starting the portal.
3. Run **Start Portal.cmd**. The first run creates a virtual environment, installs packages from requirements.txt and downloads a checksum-verified PostgreSQL 17.12 runtime under .runtime. Internet access is needed for this setup. Subsequent starts reuse it. No Windows database service is installed. Bootstrap, styles and scripts are served from this project.
4. On a clean database, set the administrator credentials in the terminal. The password is hidden during typing. Use at least 12 characters and repeat it. The ZIP excludes existing accounts, keys, databases, uploaded images and backups.
5. To run from an initialized checkout use **python run.py**. The normal server uses Waitress and listens only on 127.0.0.1. Use **python run.py --stop --stop-db** to shut it down.

## Demonstrate the workflows

1. Register a synthetic patient, sign in, save profile details and select a PNG or JPEG image. Stay below 16 MiB including request overhead. The file content must match its extension. Use a single still image of at most 40 million pixels. The packaged sample files are under tests/fixtures. The original checkout uses Lung_CT_Class_Dataset/Lung_CT_Class_Dataset.
2. Select **Upload and analyze**. Check the score, original, Grad-CAM, review prompts and disclaimer. Select **Open full result** in the scan history to revisit the saved result. If suggestions are unavailable, use **Retry recommendations** once the service is ready. This reuses the prediction.
3. As administrator, create a doctor, approve the account and assign it to the patient. Use a distinct temporary password and change it in **Account**. The approval step and the assignment step are both required.
4. As patient, request a future 30-minute appointment. Times on the portal are UTC. As doctor, approve, reject or propose a future date and time with a reason. The patient can confirm the proposal or cancel. Only an approved appointment can be marked completed.
5. As doctor, review the assigned history and add comments and final feedback. Both are visible to the patient. As administrator, check appointments and the most recent 100 audit records. Resolve open appointments before unassigning a doctor.

## Data, security and recovery

- PostgreSQL runs at 127.0.0.1 on port 55432. The portal uses a dedicated database role without server administration rights. The Windows user and SYSTEM have access to the private database and key folder under instance/local. Protect the entire project with a private Windows account and encrypted storage. Files and offline backups have no additional application-level encryption.
- When an existing instance/hospital.db is present, the bundled PostgreSQL launcher imports it only into empty tables, preserving IDs and checking counts. Subsequent writes go to PostgreSQL. **python run.py --sqlite** is a separate development mode. It does not synchronize changes. Do not switch modes for everyday use.
- The schema includes users, patients, doctors, doctor_patients, scans, predictions, doctor_feedback, appointments, notifications and audit_logs. Images are held under instance/private_storage/scans. Only the owner and assigned doctors can retrieve them through the application. The result page reads the saved prediction by ID.
- ResNet50 uses the supplied model_assets/lung_nodule_resnet50.pth checkpoint. Each new prediction records its checksum. Grad-CAM uses gradients of the chosen class. The model score is uncalibrated. The highlight cannot establish a lesion. The upload checks cannot verify that the file is a CT. DICOM series are unsupported.
- MedGemma receives a text prompt with the model label and score. It receives no patient record or image. It can still produce incorrect text. The output checks cover structure, duplicates and some inappropriate content. All suggestions require review.
- To back up the bundled database, close it using **Stop Portal.cmd**, then run **.venv\Scripts\python.exe scripts\backup_local.py**. Keep the portal stopped until verification completes. The archive under instance/local/backups contains PostgreSQL files, database keys and private images. Keep a protected copy separately. It does not back up a custom database or the separate SQLite database.
- To restore, stop the portal and use **.venv\Scripts\python.exe scripts\backup_local.py --restore "path-to-archive.zip" "C:\Private\RestoredInstance"** with a new, private destination and your own trusted backup. In PowerShell set **$env:LUNG_INSTANCE = 'C:\Private\RestoredInstance'** and run **python run.py** in the same terminal. Use the same setting when stopping or backing up that instance. The original data stays in place.

## Repeat the checks

From the project root after setup, run the following in PowerShell.

    .\.venv\Scripts\python.exe -m compileall -q app scripts tests run.py main.py
    .\.venv\Scripts\python.exe scripts\check_suite.py
    .\.venv\Scripts\python.exe scripts\check_local.py

The first suite uses temporary SQLite data and controlled service responses. Warning logs are expected for outage and malformed-text cases. The second creates temporary PostgreSQL storage on port 55433 and a temporary Waitress server on port 5081. It requires real local MedGemma generation for both examples and removes the temporary records on exit.

## Scope

This is a single-computer academic application. There is no remote deployment. It has no independent clinical performance evaluation, regulatory sign-off, hospital identity integration, network TLS configuration or multi-user load qualification. Use synthetic or de-identified examples for the demonstration. The supplied test images come from the project's classification dataset and do not measure accuracy.
