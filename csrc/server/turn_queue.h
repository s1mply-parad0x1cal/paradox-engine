#pragma once
#include "paradox_tap.h"
#include <algorithm>
#include <poll.h>

namespace pdx::server {

enum class WorkKind { Chat, Detached, Responses, DeleteResponse };

struct TurnWorkItem {
    WorkKind kind = WorkKind::Chat;
    ClientTag client = ClientTag::Http;
    int fd = -1;
    uint64_t turn = 0;
    size_t bytes = 0;
    std::vector<char> payload;
};

// Access under work_mu. Slot 0 is reserved for the single worker, even
// between admission and wake-up. Once acquired it never moves until finish().
// Rotate preallocated vectors (not request bytes) when reclaiming a slot.
class TurnQueue {
    std::vector<TurnWorkItem> slots;
    std::atomic<int> &waiting;
    size_t count = 0;
    bool active = false;

    void discard(size_t i) {
        if (slots[i].fd >= 0)
            close(slots[i].fd);
        slots[i].fd = -1;
        std::rotate(slots.begin() + i, slots.begin() + i + 1, slots.begin() + count);
        --count;
        waiting.store(count ? int(count - 1) : 0, std::memory_order_relaxed);
    }

public:
    TurnQueue(size_t depth, size_t max_bytes, std::atomic<int> &queued)
        : slots(depth + 1), waiting(queued) {
        for (auto &slot : slots)
            slot.payload.resize(max_bytes);
    }
    ~TurnQueue() {
        while (count)
            discard(count - 1);
    }
    TurnQueue(const TurnQueue &) = delete;
    TurnQueue &operator=(const TurnQueue &) = delete;

    bool busy() const { return count != 0; }
    bool decoding() const { return active && slots.front().kind != WorkKind::DeleteResponse; }

    void prune() {
        for (size_t i = active ? 1 : 0; i < count;) {
            pollfd p{slots[i].fd, POLLRDHUP, 0};
            if (p.fd >= 0 && poll(&p, 1, 0) > 0 && (p.revents & (POLLRDHUP | POLLHUP | POLLERR | POLLNVAL)))
                discard(i);
            else
                ++i;
        }
    }

    // Only a successful, attached admission transfers the client descriptor.
    bool enqueue(WorkKind kind, ClientTag client, int fd, uint64_t turn, View body) {
        prune();
        if (count == slots.size())
            return false;
        auto &slot = slots[count];
        demand(body.size() <= slot.payload.size(), "request too large");
        if (!body.empty())
            std::memcpy(slot.payload.data(), body.data(), body.size());
        slot.bytes = body.size();
        slot.kind = kind;
        slot.client = client;
        slot.fd = kind == WorkKind::Detached ? -1 : fd;
        slot.turn = turn;
        waiting.store(int(count++), std::memory_order_relaxed);
        return true;
    }

    TurnWorkItem *acquire() {
        prune();
        if (active || !count)
            return nullptr;
        active = true;
        return &slots.front();
    }

    void finish() {
        active = false;
        discard(0);
    }
};
} // namespace pdx::server
