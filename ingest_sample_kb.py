# Modified from entbappy's tutorial project. See NOTICE and CHANGES.md.
"""Publish the sample documents to Pinecone: python ingest_sample_kb.py"""
from app.core.config import get_settings
from app.services.policies import list_policies, load_samples


def main() -> None:
    if get_settings().demo_mode:
        print("Demo mode keeps documents in memory and the server loads the samples itself.")
        return
    load_samples()
    for policy in list_policies():
        if policy.active:
            print(f"{policy.title}: version {policy.version}, {policy.chunks} passages")


if __name__ == "__main__":
    main()
