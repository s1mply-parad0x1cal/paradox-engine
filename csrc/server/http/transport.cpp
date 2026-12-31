#include "transport.h"
#include "paradox_tap.h"
#include <arpa/inet.h>
#include <atomic>
#include <chrono>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

namespace pdx::server {

using namespace std::literals;
volatile sig_atomic_t quitting = 0;
using Time = std::chrono::steady_clock;
static void terminate(int) { quitting = 1; }

static int bound_listen_port = 0;
int listen_port() { return bound_listen_port; }

int listen_local(int port) {
    struct sigaction action{};
    action.sa_handler = terminate;
    sigemptyset(&action.sa_mask);
    sigaction(SIGTERM, &action, nullptr);
    sigaction(SIGINT, &action, nullptr);
    signal(SIGPIPE, SIG_IGN);
    int fd = socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
    if (fd >= 0 && port > 0) {
        int one = 1;
        (void)setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    }
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    demand(fd >= 0 && bind(fd, (sockaddr *)&addr, sizeof(addr)) == 0 && listen(fd, 32) == 0,
           "localhost bind failed");
    socklen_t n = sizeof(addr);
    demand(getsockname(fd, (sockaddr *)&addr, &n) == 0, "getsockname");
    bound_listen_port = ntohs(addr.sin_port);
    fprintf(stderr, "{\"listen\":\"127.0.0.1\",\"port\":%d}\n", bound_listen_port);
    return fd;
}
int ready(int fd, short flags, int ms) {
    pollfd p{fd, flags, 0};
    int n = poll(&p, 1, ms);
    if (n <= 0)
        return 0;
    return p.revents;
}
static std::atomic<int> active_client{-1};
static std::atomic<bool> explicit_abort{false};
void set_active_client(int fd) { active_client.store(fd, std::memory_order_release); }
bool abort_requested() { return explicit_abort.load(std::memory_order_acquire); }
void request_explicit_abort() { explicit_abort.store(true, std::memory_order_release); }
void clear_explicit_abort() { explicit_abort.store(false, std::memory_order_release); }
bool interrupted() {
    if (quitting || explicit_abort.load(std::memory_order_acquire))
        return true;
    int cli = active_client.load(std::memory_order_acquire);
    return cli >= 0 && (ready(cli, POLLRDHUP, 0) & (POLLHUP | POLLERR | POLLRDHUP));
}
bool send_all(int fd, View msg) {
    if (fd < 0)
        return true;
    auto deadline = Time::now() + 5s;
    while (!msg.empty() && !quitting) {
        auto n = send(fd, msg.data(), msg.size(), MSG_NOSIGNAL);
        if (n > 0)
            msg.remove_prefix(n);
        else if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)) {
            if (Time::now() >= deadline)
                return false;
            ready(fd, POLLOUT, 25);
        } else
            return false;
    }
    return msg.empty();
}
bool reply(int fd, const char *status, View body) {
    char header[256];
    int n = snprintf(
        header, sizeof(header),
        "HTTP/1.1 %s\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: %zu\r\n\r\n",
        status, body.size());
    return send_all(fd, bounded_snprintf_view(header, sizeof(header), n)) && send_all(fd, body);
}
Request read_request(int fd, std::vector<char> &buf) {
    auto deadline = Time::now() + 5s;
    size_t used = 0, body = 0, length = 0, start = 0;
    View line;
    Request out{};
    while (!quitting && Time::now() < deadline) {
        if (!ready(fd, POLLIN, 25))
            continue;
        auto n = recv(fd, buf.data() + used, buf.size() - used, 0);
        demand(n > 0, "incomplete request");
        used += size_t(n);
        if (try_parse_http_request(buf.data(), used, buf.size(), start, body, length, line, out))
            return out;
    }
    throw std::runtime_error("request timeout");
}

} // namespace pdx::server
