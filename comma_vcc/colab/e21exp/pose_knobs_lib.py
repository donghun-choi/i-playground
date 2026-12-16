"""1위 (PR #158) dz_bitcoder.Decoder 의 짝인 이진 산술 부호기 (LZMA 식 carry). 1위 코드 디렉터리가 sys.path 에 있어야 한다."""

import dz_bitcoder as BC


class Enc:
    def __init__(self):
        self.low, self.range, self.cache, self.csize, self.out = 0, 0xFFFFFFFF, 0, 1, bytearray()

    def _shift(self):
        if (self.low & 0xFFFFFFFF) < 0xFF000000 or self.low >> 32:
            carry, temp = self.low >> 32, self.cache
            while True:
                self.out.append((temp + carry) & 0xFF)
                temp = 0xFF
                self.csize -= 1
                if self.csize == 0:
                    break
            self.cache = (self.low & 0xFFFFFFFF) >> 24
        self.csize += 1
        self.low = ((self.low & 0xFFFFFFFF) << 8) & 0xFFFFFFFF

    def encode(self, model, bit):
        bound = (self.range >> BC.PROB_BITS) * model.p0()
        if bit:
            self.low += bound
            self.range -= bound
        else:
            self.range = bound
        model.update(bit)
        while self.range < 1 << 24:
            self.range = (self.range << 8) & 0xFFFFFFFF
            self._shift()

    def bit(self, model, value):
        """dz_render._int / _mag 가 부르는 이름 (부호화 쪽)."""
        self.encode(model, value)
        return value

    def finish(self):
        for _ in range(5):
            self._shift()
        return bytes(self.out[1:])  # LZMA 의 맨 앞 0 바이트 (디코더는 4바이트로 시작)
