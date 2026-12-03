import base58
from Crypto.Cipher import DES3
from Crypto.Util.Padding import unpad
import binascii

ciphertext_hex = "ad9bf71c6d25a204df4aab858a2f102908867020b6f84c89"
ciphertext = binascii.unhexlify(ciphertext_hex)

key_base58 = "VAmBKGUNflwLTC8FVF6LzaPwdxUnuKQ2"
key_bytes = base58.b58decode(key_base58)

# 确保 24 字节
key_bytes = key_bytes[:24]

# 尝试 ECB
cipher = DES3.new(key_bytes, DES3.MODE_ECB)
plaintext_bytes = cipher.decrypt(ciphertext)

print("解密后的 bytes（hex）:", plaintext_bytes.hex())

