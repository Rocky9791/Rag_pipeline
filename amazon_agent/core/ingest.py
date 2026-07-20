from .chunking import chunk_text
from .hybrid_search import HybridSearcher

def extract_header_from_text(doc):
    return doc[:60]

def build_index(corpus: list[str], chunk_size: int, overlap: int):
    """
    TODO:
    1. Run each document in `corpus` through chunk_text().
    2. Collect ALL resulting chunks into a single flat list (this is what 
       HybridSearcher will be built on).
    3. ALSO build a mapping so you can trace each chunk back to which 
       original document index it came from — you'll want this for citations 
       later. A parallel list `chunk_to_source_doc: list[int]` works fine: 
       chunk_to_source_doc[i] = index of the CORPUS entry that produced 
       all_chunks[i].
    4. Build and return a HybridSearcher over all_chunks (not over the raw corpus).
    
    Return: (searcher, all_chunks, chunk_to_source_doc)
    """
    
    all_chunks = []
    chunk_to_source_doc = []

    for i, doc in enumerate(corpus):
        if not isinstance(doc, str):
            raise ValueError("All documents in corpus must be strings")         
        
        chunks = chunk_text(doc, chunk_size = chunk_size, overlap = overlap)
        header = extract_header_from_text(doc)

        for chunk in chunks:
            all_chunks.append(f"{header}: {chunk}")
            chunk_to_source_doc.append(i)

    """BM25 works better on smaller text
    Embeddings are more precise on chunks , so not using corpus or docs to fetch searcher"""
    
    for i,text in enumerate(all_chunks):
        # print the chunk with its source document index mapped to document number for citation 
        print(f"Chunk {i+1} (from doc {chunk_to_source_doc[i]}): {text}")


    
    searcher = HybridSearcher(all_chunks) # just searcher instant is created here so chill bro 

    return searcher, all_chunks, chunk_to_source_doc

CORPUS = [
    # PhoneX Pro
    "The PhoneX Pro is equipped with a 5000mAh battery that delivers up to 2 days of use under moderate load, including messaging, browsing, and social media. Under heavy use, such as gaming or video streaming, battery life drops to approximately 8-10 hours. The device supports 65W fast charging, reaching 50% charge in 15 minutes and a full charge in 38 minutes.",
    "The PhoneX Pro carries an IP68 rating, meaning it is protected against dust ingress and can withstand full submersion in fresh water up to 1.5 meters for 30 minutes. It is not rated for salt water or high-pressure water exposure, and submersion in pools with chlorinated water may void the waterproofing warranty.",
    "The PhoneX Pro features a 6.7-inch AMOLED display with a 120Hz refresh rate and peak brightness of 1600 nits, making outdoor visibility strong even in direct sunlight. The display uses Gorilla Glass Victus 2 for scratch and drop resistance.",
    "The rear camera system on the PhoneX Pro includes a 50MP primary sensor, a 12MP ultrawide lens, and a 10MP telephoto lens with 3x optical zoom. Night mode photography is significantly improved over the previous generation due to a larger sensor size.",
    "The PhoneX Pro ships with 256GB of internal storage as the base configuration, with a 512GB option available. There is no expandable storage via microSD on this model.",
    "The PhoneX Pro comes with a standard 1-year manufacturer warranty covering defects in materials and workmanship. Extended warranty plans covering accidental damage are available for purchase separately within 30 days of buying the device.",
    "Software updates for the PhoneX Pro are guaranteed for 4 years of OS upgrades and 5 years of security patches from the original release date.",

    # Galaxy Z
    "The Galaxy Z is powered by a 4500mAh battery, providing roughly 1.5 days of moderate use. It supports 45W wired fast charging, reaching 65% charge in 30 minutes, though it does not reach full charge as quickly as the PhoneX Pro's 65W charger.",
    "The Galaxy Z has an IP67 rating, meaning it is water-resistant but only rated for submersion up to 1 meter for 30 minutes, and is not designed for the deeper submersion tolerance that IP68 devices like the PhoneX Pro offer.",
    "The Galaxy Z's display is a 6.5-inch Dynamic AMOLED panel with a 90Hz refresh rate, noticeably lower than the PhoneX Pro's 120Hz panel, which affects scrolling smoothness in fast-motion content.",
    "The Galaxy Z's camera setup includes a 50MP main sensor and a 12MP ultrawide lens, but lacks a dedicated telephoto lens, relying instead on digital zoom beyond 2x, which results in lower image quality at long distances compared to the PhoneX Pro.",
    "The Galaxy Z is available in 128GB and 256GB storage configurations, both without expandable storage support.",
    "The Galaxy Z includes a 1-year manufacturer warranty identical in coverage terms to the PhoneX Pro's standard warranty.",

    # Common troubleshooting / errors
    "Error code E-4092 on either device indicates a firmware mismatch that typically occurs during an incomplete or interrupted software update. Restarting the device and reinstalling the latest available update usually resolves this error.",
    "If a device becomes unresponsive after a software update, holding the power and volume-down buttons simultaneously for 10 seconds will force a restart without erasing user data.",
    "Devices that overheat during charging should be unplugged immediately and allowed to cool in a well-ventilated area; continued charging while overheated can degrade battery health over time.",
    "If the fingerprint sensor stops responding after an update, clearing the fingerprint data in settings and re-enrolling the fingerprint typically resolves the issue.",

    # Accessories / policy
    "Both the PhoneX Pro and Galaxy Z support Qi-standard wireless charging at up to 15W, compatible with most third-party wireless charging pads on the market.",
    "Returns are accepted within 14 days of delivery provided the device is undamaged and in its original packaging; a restocking fee of 10% applies to opened but undamaged returns.",
]


# if __name__ == "__main__":
    #from ingest import CORPUS  # or define CORPUS in this file directly
   # searcher, chunks, sources = build_index(CORPUS,chunk_size=300, overlap=50)
   # print(f"Corpus: {len(CORPUS)} documents → {len(chunks)} chunks")
    
    # Sanity check: run one real query and confirm chunk-level retrieval works
   # results = searcher.hybrid_search("does the phonex pro charge faster than the galaxy z", top_k=3)
    #for text, idx in results:
    #    print(f"[chunk {idx} ← doc {sources[idx]}] {text[:100]}...")