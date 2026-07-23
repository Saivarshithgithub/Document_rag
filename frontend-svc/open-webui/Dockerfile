FROM ghcr.io/open-webui/open-webui:0.9.2

# Copy the UI patching script
COPY inject_css.py /tmp/inject_css.py

# Run the patch to inject custom CSS/JS
RUN python3 /tmp/inject_css.py