import hashlib

class Block:
    def __init__(self, index, data, prev_hash):
        self.index = index
        self.data = data
        self.prev_hash = prev_hash
        self.hash = self.compute_hash()

    def compute_hash(self):
        return hashlib.sha256(
            (str(self.index) + str(self.data) + str(self.prev_hash)).encode()
        ).hexdigest()

class Blockchain:
    def __init__(self):
        self.chain = []
        self.create_genesis()

    def create_genesis(self):
        self.chain.append(Block(0, "Genesis", "0"))

    def add_block(self, data):
        prev_hash = self.chain[-1].hash
        block = Block(len(self.chain), data, prev_hash)
        self.chain.append(block)

    def validate(self):
        for i in range(1, len(self.chain)):
            if self.chain[i].prev_hash != self.chain[i-1].hash:
                return False
        return True

def merkle_root(data):
    hashes = [hashlib.sha256(str(d).encode()).hexdigest() for d in data]

    while len(hashes) > 1:
        temp = []
        for i in range(0, len(hashes), 2):
            pair = hashes[i] + (hashes[i+1] if i+1 < len(hashes) else hashes[i])
            temp.append(hashlib.sha256(pair.encode()).hexdigest())
        hashes = temp

    return hashes[0]
