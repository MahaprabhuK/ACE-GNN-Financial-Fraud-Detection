from collections import OrderedDict


class GraphCache:
    """
    In-memory cache for adaptive transaction subgraphs.

    The cache stores previously computed subgraphs so that
    repeated context requests can be reused instead of
    recomputed.
    """

    def __init__(self, max_size=1000):
        self.max_size = max_size

        self.cache = OrderedDict()

        self.hits = 0
        self.misses = 0

    # --------------------------------------------------------
    # GET
    # --------------------------------------------------------

    def get(self, key):
        """
        Retrieve a cached subgraph.

        Returns:
            Cached object if present.
            None if not present.
        """

        if key in self.cache:

            self.hits += 1

            # Mark as recently used
            self.cache.move_to_end(key)

            return self.cache[key]

        self.misses += 1

        return None

    # --------------------------------------------------------
    # PUT
    # --------------------------------------------------------

    def put(self, key, value):
        """
        Store a subgraph in the cache.
        """

        # If key already exists, remove it first
        if key in self.cache:

            del self.cache[key]

        self.cache[key] = value

        # Remove oldest entry if cache is full
        if len(self.cache) > self.max_size:

            self.cache.popitem(
                last=False
            )

    # --------------------------------------------------------
    # CONTAINS
    # --------------------------------------------------------

    def contains(self, key):
        """
        Check whether a key exists without
        changing hit/miss statistics.
        """

        return key in self.cache

    # --------------------------------------------------------
    # CLEAR
    # --------------------------------------------------------

    def clear(self):
        """
        Clear the cache and reset statistics.
        """

        self.cache.clear()

        self.hits = 0
        self.misses = 0

    # --------------------------------------------------------
    # STATISTICS
    # --------------------------------------------------------

    @property
    def hit_rate(self):

        total_requests = (
            self.hits + self.misses
        )

        if total_requests == 0:
            return 0.0

        return self.hits / total_requests

    def stats(self):

        return {
            "size": len(self.cache),
            "max_size": self.max_size,
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": self.hit_rate,
        }


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    print("=" * 60)
    print("GRAPH CACHE TEST")
    print("=" * 60)

    cache = GraphCache(
        max_size=3
    )

    # First request → MISS
    key = ("transaction_1", 2)

    result = cache.get(key)

    print("\nFirst request:")
    print("Result:", result)

    # Store result
    cache.put(
        key,
        "adaptive_subgraph_1"
    )

    # Second request → HIT
    result = cache.get(key)

    print("\nSecond request:")
    print("Result:", result)

    print("\nCache statistics:")

    print(
        f"Hits     : {cache.hits}"
    )

    print(
        f"Misses   : {cache.misses}"
    )

    print(
        f"Hit rate : "
        f"{cache.hit_rate:.2%}"
    )