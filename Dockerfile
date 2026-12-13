FROM gcr.io/distroless/cc-debian13:nonroot@sha256:c1d567fe26771fdc8e105374fd74518b8c0b0835854e50002155f8bf0c5b3136
LABEL org.opencontainers.image.source="https://github.com/abatilo/blink"
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility
ENV LD_LIBRARY_PATH=/usr/local/nvidia/lib64:/usr/lib/x86_64-linux-gnu:/lib/x86_64-linux-gnu
COPY --chmod=0444 target/release/blink.cubin /blink.cubin
COPY --chmod=0555 target/release/blink /blink
USER 65532:65532
ENTRYPOINT ["/blink"]
CMD ["--version"]
