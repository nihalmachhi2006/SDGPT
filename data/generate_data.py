import json
import os

# -----------------------------
# New system design topics
# -----------------------------
new_topics = [
    "Design a Twitter/X Clone",
    "Design a YouTube Video Platform",
    "Design a WhatsApp Messaging App",
    "Design an E-Commerce Platform like Amazon",
    "Design a Food Delivery App like Uber Eats",
    "Design a Parking Lot System",
    "Design a Hotel Booking System like Booking.com",
    "Design a Stock Trading Platform",
    "Design a Music Streaming Service like Spotify",
    "Design a Google Maps Navigation System",
    "Design a Flight Booking System",
    "Design a Healthcare Appointment System",
    "Design a Blogging Platform like Medium",
    "Design a Code Repository like GitHub",
    "Design an Online Learning Platform like Udemy",
    "Design a Payment Gateway like Stripe",
    "Design a Job Portal like LinkedIn",
    "Design a Real-Time Collaborative Editor like Google Docs",
    "Design a Content Delivery Network CDN",
    "Design a Fraud Detection System",
]

# -----------------------------
# Reusable structured template
# -----------------------------
def make_response(topic):
    return f"""1. Functional Requirements:
- Users can perform core CRUD operations for {topic}
- Support user authentication and authorization
- Real-time updates where applicable
- Search and filter functionality
- Admin dashboard for management

2. Non-Functional Requirements:
- 99.99% availability
- Less than 100ms API response latency
- Horizontal scalability to millions of users
- Data durability with backups
- End-to-end encryption and security

3. High-Level Architecture:
Client → CDN → Load Balancer → API Gateway → Microservices → Cache → Database
- Event-driven architecture using Kafka for async processing
- Redis for caching hot data and session management
- Object storage for media and file uploads

4. Database Design:
Tables:
- users (id, username, email, password_hash, created_at)
- items (id, user_id, content, metadata, created_at, updated_at)
- events (id, type, user_id, payload, timestamp)
- Use PostgreSQL for relational and transactional data
- Redis for caching frequently accessed records
- Elasticsearch for full-text search queries

5. Scaling Strategy:
- Horizontal scaling of stateless API servers behind load balancer
- Database sharding by user_id using consistent hashing
- Cache top 20 percent of hot data in Redis with LRU eviction
- CDN for static assets and media delivery globally
- Kafka for async processing of background jobs

6. Trade-offs:
- Microservices improve scalability but increase operational complexity
- Caching improves read speed but risks serving stale data
- Async processing improves throughput but introduces eventual consistency
- Sharding improves horizontal scale but complicates cross-shard queries
- CDN reduces latency but increases infrastructure cost"""


# -----------------------------
# Load existing data
# -----------------------------
output_path = "train.jsonl"
existing = []

if os.path.exists(output_path):
    with open(output_path, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                existing.append(json.loads(line))
    print(f"📂 Existing samples: {len(existing)}")
else:
    print("⚠️  No existing train.jsonl found — creating fresh file")

# -----------------------------
# Add new samples
# -----------------------------
existing_instructions = {s["instruction"] for s in existing}
new_samples = []

for topic in new_topics:
    if topic not in existing_instructions:
        new_samples.append({
            "instruction": topic,
            "response": make_response(topic),
        })

all_samples = existing + new_samples

# -----------------------------
# Write back
# -----------------------------
with open(output_path, "w") as f:
    for sample in all_samples:
        f.write(json.dumps(sample) + "\n")

print(f"✅ Total samples now: {len(all_samples)}")
print(f"   Added: {len(new_samples)} new samples")
print(f"   File: {os.path.abspath(output_path)}")
print("\n▶  Next: cd ../training && python train.py")