FROM scratch
LABEL org.opencontainers.image.source="https://github.com/abatilo/blink"
COPY --chmod=0555 target/x86_64-unknown-linux-musl/release/blink /blink
USER 65532:65532
ENTRYPOINT ["/blink"]
CMD ["--version"]
