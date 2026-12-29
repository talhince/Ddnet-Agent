// teedemo.cpp - demo chunk decompression (Huffman + variable int).
//
// Ported from DDNet: src/engine/shared/huffman.cpp, compression.cpp
// (c) Magnus Auvinen and DDNet contributors, zlib-style license.

#include <algorithm>
#include <cstdint>

#if defined(_WIN32)
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif

namespace {

constexpr int EOF_SYMBOL = 256;
constexpr int MAX_SYMBOLS = EOF_SYMBOL + 1;
constexpr int MAX_NODES = MAX_SYMBOLS * 2 - 1;

const unsigned s_aFreqTable[MAX_SYMBOLS] = {
	1 << 30, 4545, 2657, 431, 1950, 919, 444, 482, 2244, 617, 838, 542, 715, 1814, 304, 240, 754, 212, 647, 186,
	283, 131, 146, 166, 543, 164, 167, 136, 179, 859, 363, 113, 157, 154, 204, 108, 137, 180, 202, 176,
	872, 404, 168, 134, 151, 111, 113, 109, 120, 126, 129, 100, 41, 20, 16, 22, 18, 18, 17, 19,
	16, 37, 13, 21, 362, 166, 99, 78, 95, 88, 81, 70, 83, 284, 91, 187, 77, 68, 52, 68,
	59, 66, 61, 638, 71, 157, 50, 46, 69, 43, 11, 24, 13, 19, 10, 12, 12, 20, 14, 9,
	20, 20, 10, 10, 15, 15, 12, 12, 7, 19, 15, 14, 13, 18, 35, 19, 17, 14, 8, 5,
	15, 17, 9, 15, 14, 18, 8, 10, 2173, 134, 157, 68, 188, 60, 170, 60, 194, 62, 175, 71,
	148, 67, 167, 78, 211, 67, 156, 69, 1674, 90, 174, 53, 147, 89, 181, 51, 174, 63, 163, 80,
	167, 94, 128, 122, 223, 153, 218, 77, 200, 110, 190, 73, 174, 69, 145, 66, 277, 143, 141, 60,
	136, 53, 180, 57, 142, 57, 158, 61, 166, 112, 152, 92, 26, 22, 21, 28, 20, 26, 30, 21,
	32, 27, 20, 17, 23, 21, 30, 22, 22, 21, 27, 25, 17, 27, 23, 18, 39, 26, 15, 21,
	12, 18, 18, 27, 20, 18, 15, 19, 11, 17, 33, 12, 18, 15, 19, 18, 16, 26, 17, 18,
	9, 10, 25, 22, 22, 17, 20, 16, 6, 16, 15, 20, 14, 18, 24, 335, 1};

struct CTree
{
	int m_aaLeaves[MAX_NODES][2];
	int m_Root;

	CTree()
	{
		struct CNode
		{
			int m_Id, m_Freq;
		};
		CNode aStorage[MAX_SYMBOLS];
		CNode *apLeft[MAX_SYMBOLS];
		for(int i = 0; i < MAX_SYMBOLS; i++)
		{
			m_aaLeaves[i][0] = m_aaLeaves[i][1] = -1;
			aStorage[i] = {i, (int)s_aFreqTable[i]};
			apLeft[i] = &aStorage[i];
		}
		int NumNodes = MAX_SYMBOLS;
		for(int Left = MAX_SYMBOLS; Left > 1; Left--)
		{
			std::stable_sort(apLeft, apLeft + Left, [](const CNode *a, const CNode *b) { return b->m_Freq < a->m_Freq; });
			m_aaLeaves[NumNodes][0] = apLeft[Left - 1]->m_Id;
			m_aaLeaves[NumNodes][1] = apLeft[Left - 2]->m_Id;
			apLeft[Left - 2]->m_Id = NumNodes;
			apLeft[Left - 2]->m_Freq = apLeft[Left - 1]->m_Freq + apLeft[Left - 2]->m_Freq;
			NumNodes++;
		}
		m_Root = NumNodes - 1;
	}
};

int HuffmanDecompress(const uint8_t *pSrc, int SrcSize, uint8_t *pDst, int DstSize)
{
	static const CTree s_Tree;
	int Out = 0;
	int Node = s_Tree.m_Root;
	for(int i = 0; i < SrcSize; i++)
	{
		for(int Bit = 0; Bit < 8; Bit++)
		{
			Node = s_Tree.m_aaLeaves[Node][(pSrc[i] >> Bit) & 1];
			if(Node < MAX_SYMBOLS) // leaf
			{
				if(Node == EOF_SYMBOL)
					return Out;
				if(Out >= DstSize)
					return -1;
				pDst[Out++] = (uint8_t)Node;
				Node = s_Tree.m_Root;
			}
		}
	}
	return -1;
}

// returns number of ints, or -1
int VarIntDecompress(const uint8_t *pSrc, int SrcSize, int32_t *pDst, int DstInts)
{
	int Out = 0;
	int i = 0;
	while(i < SrcSize)
	{
		if(Out >= DstInts)
			return -1;
		const int Sign = (pSrc[i] >> 6) & 1;
		uint32_t Value = pSrc[i] & 0x3F;
		static const int s_aMasks[] = {0x7F, 0x7F, 0x7F, 0x0F};
		static const int s_aShifts[] = {6, 6 + 7, 6 + 7 + 7, 6 + 7 + 7 + 7};
		for(int k = 0; k < 4; k++)
		{
			if(!(pSrc[i] & 0x80))
				break;
			if(++i >= SrcSize)
				return -1;
			Value |= (uint32_t)(pSrc[i] & s_aMasks[k]) << s_aShifts[k];
		}
		i++;
		pDst[Out++] = (int32_t)Value ^ -Sign;
	}
	return Out;
}

} // namespace

// Chunk payload -> ints. Returns number of ints written, or -1 on error.
API int ts_demo_decompress(const uint8_t *src, int src_size, int32_t *dst, int dst_ints)
{
	static uint8_t s_aBuffer[256 * 1024];
	const int Size = HuffmanDecompress(src, src_size, s_aBuffer, sizeof(s_aBuffer));
	if(Size < 0)
		return -1;
	return VarIntDecompress(s_aBuffer, Size, dst, dst_ints);
}

// Network packet payload (Huffman only). Returns number of bytes written, or -1 on error.
API int ts_huffman_decompress(const uint8_t *src, int src_size, uint8_t *dst, int dst_size)
{
	return HuffmanDecompress(src, src_size, dst, dst_size);
}
