// The allocator of musl has one lock for all threads: a search on 16 threads spent most of its time waiting for it
// (4.7 times slower than against glibc). The static builds use mimalloc instead.
#[cfg(target_env = "musl")]
#[global_allocator]
static ALLOCATOR: mimalloc::MiMalloc = mimalloc::MiMalloc;

fn main() -> std::process::ExitCode {
    icarus::cli::run()
}
