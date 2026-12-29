// Tile ızgarasında çok kaynaklı Dijkstra (Faz 5: ilerleme alanları). Fizikle ilgisi yok.
//
// Hücre maliyeti cost[i] <= 0 ise geçilmez. 8 komşu; çapraz adım yalnızca iki köşe hücresi de açıksa.
// restr[i]: stopper kısıtları (1 aşağı, 2 sol, 4 yukarı, 8 sağ gidilemez).
//
// reverse != 0: kaynaklar hedeftir; dist[p] = p'den hedefe gitmenin bedeli (p -> c adımları, c'ye giriş bedeli).
// reverse == 0: kaynaklardan dışarı doğru (en yakın kaynağı bulmak için).
// links: (from, to) ışınlanmaları. from hücresinden yalnızca bu bağlantılarla çıkılır (yalnız reverse).
// Çıktılar: dist (ağırlıklı bedel), len (aynı yolun tile cinsinden boyu), origin (ulaşılan kaynağın sırası).
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <queue>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif

API void ts_dijkstra(int w, int h, const float *cost, const uint8_t *restr, int reverse, int n_links, const int32_t *links,
	int n_src, const int32_t *src, float *dist, float *len, int32_t *origin)
{
	const int n = w * h;
	const float Inf = std::numeric_limits<float>::infinity();
	const float Heavy = 100.0f; // bundan pahalı hücreler (freeze) çapraz köşe olarak sayılmaz
	std::vector<double> D(n, std::numeric_limits<double>::infinity());
	for(int i = 0; i < n; i++)
	{
		dist[i] = len[i] = Inf;
		origin[i] = -1;
	}

	std::vector<uint8_t> IsEntry(n, 0);
	std::unordered_map<int, std::vector<int>> Entries; // çıkış -> girişler
	for(int k = 0; k < n_links; k++)
	{
		IsEntry[links[2 * k]] = 1;
		Entries[links[2 * k + 1]].push_back(links[2 * k]);
	}

	using Item = std::pair<double, int>;
	std::priority_queue<Item, std::vector<Item>, std::greater<Item>> Q;
	for(int k = 0; k < n_src; k++)
	{
		const int i = src[k];
		D[i] = 0;
		len[i] = 0;
		origin[i] = k;
		Q.push({0.0, i});
	}

	auto Relax = [&](int From, int To, double Nd, float Nl) {
		if(Nd < D[To])
		{
			D[To] = Nd;
			len[To] = Nl;
			origin[To] = origin[From];
			Q.push({Nd, To});
		}
	};
	// a hücresinden (dx, dy) yönüne adım atılabilir mi (stopper)
	auto Allowed = [&](int a, int b, int dx, int dy) {
		if(!restr)
			return true;
		int Bits = (dy > 0 ? 1 : 0) | (dx < 0 ? 2 : 0) | (dy < 0 ? 4 : 0) | (dx > 0 ? 8 : 0);
		return ((restr[a] | restr[b]) & Bits) == 0;
	};

	while(!Q.empty())
	{
		const auto [d, c] = Q.top();
		Q.pop();
		if(d > D[c])
			continue;
		dist[c] = (float)d;
		const int cx = c % w, cy = c / w;
		for(int oy = -1; oy <= 1; oy++)
		{
			for(int ox = -1; ox <= 1; ox++)
			{
				const int px = cx + ox, py = cy + oy;
				if((!ox && !oy) || px < 0 || px >= w || py < 0 || py >= h)
					continue;
				const int p = py * w + px;
				if(cost[p] <= 0 || (reverse && IsEntry[p]))
					continue;
				// hareket yönü: reverse ise p -> c, değilse c -> p
				const int From = reverse ? p : c, To = reverse ? c : p;
				const int dx = reverse ? -ox : ox, dy = reverse ? -oy : oy;
				const bool Diag = ox && oy;
				if(Diag)
				{
					const int a = cy * w + px, b = py * w + cx;
					if(cost[a] <= 0 || cost[b] <= 0)
						continue;
					if((cost[a] >= Heavy || cost[b] >= Heavy) && cost[c] < Heavy && cost[p] < Heavy)
						continue;
					if(restr && (restr[a] || restr[b] || restr[From] || restr[To]))
						continue;
				}
				else if(!Allowed(From, To, dx, dy))
					continue;
				const float Step = Diag ? 1.41421356f : 1.0f;
				Relax(c, p, d + (double)Step * cost[To], len[c] + Step);
			}
		}
		if(reverse)
		{
			auto It = Entries.find(c);
			if(It != Entries.end())
				for(int p : It->second)
					if(cost[p] > 0)
						Relax(c, p, d + 0.001, len[c]);
		}
	}
}
