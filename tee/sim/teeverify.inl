// teeverify.inl - demo doğrulama (teesim.cpp'nin sonunda #include edilir).
//
// Ardışık iki snapshot arasında tick başına tuş girdileri aranır; simülatör sonraki snapshot'ı
// alan alan birebir üretiyorsa geçiş "eşleşti" sayılır. Eşleşen durum (snapshot'ta görünmeyen
// alanlarıyla birlikte) bir sonraki geçişe taşınır; eşleşme yoksa snapshot'tan yeniden yüklenir.

// satır alanları (tee/verify.py ile aynı sıra)
enum
{
	VR_TICK = 0,
	// karşılaştırılan alanlar
	VR_X, VR_Y, VR_VEL_X, VR_VEL_Y, VR_DIRECTION, VR_JUMPED, VR_HOOK_STATE, VR_HOOK_TICK, VR_HOOK_X, VR_HOOK_Y,
	VR_HOOK_DX, VR_HOOK_DY, VR_FREEZE_END, VR_JUMPS, VR_JUMPED_TOTAL,
	// yalnızca yüklemede / aramada kullanılanlar
	VR_FREEZE_START, VR_FLAGS, VR_TELE_CHECKPOINT, VR_TARGET_X, VR_TARGET_Y,
	VR_NUM
};
constexpr int VR_FIRST_CMP = VR_X, VR_END_CMP = VR_JUMPED_TOTAL + 1;
constexpr int VERIFY_MAX_GAP = 4;
constexpr size_t VERIFY_BEAM = 8;

enum
{
	VERIFY_FLAG_ENDLESS_HOOK = 1 << 3, VERIFY_FLAG_ENDLESS_JUMP = 1 << 4, VERIFY_FLAG_MOVEMENTS_DISABLED = 1 << 20,
};

static void Observe(const CTee &t, int32_t *o)
{
	o[VR_TICK] = t.m_Tick;
	o[VR_X] = round_to_int(t.m_Pos.x);
	o[VR_Y] = round_to_int(t.m_Pos.y);
	o[VR_VEL_X] = round_to_int(t.m_Vel.x * 256.0f);
	o[VR_VEL_Y] = round_to_int(t.m_Vel.y * 256.0f);
	o[VR_DIRECTION] = t.m_Input.m_Direction; // snapshot: CCharacter::m_Input
	o[VR_JUMPED] = t.m_Jumped;
	o[VR_HOOK_STATE] = t.m_HookState;
	o[VR_HOOK_TICK] = t.m_HookTick;
	o[VR_HOOK_X] = round_to_int(t.m_HookPos.x);
	o[VR_HOOK_Y] = round_to_int(t.m_HookPos.y);
	o[VR_HOOK_DX] = round_to_int(t.m_HookDir.x * 256.0f);
	o[VR_HOOK_DY] = round_to_int(t.m_HookDir.y * 256.0f);
	o[VR_FREEZE_END] = t.m_DeepFrozen ? -1 : (t.m_FreezeTime == 0 ? 0 : t.m_Tick + t.m_FreezeTime);
	o[VR_JUMPS] = t.m_Jumps;
	o[VR_JUMPED_TOTAL] = t.m_JumpedTotal;
}

static void LoadRow(CSim &Sim, CTee &t, const int32_t *r)
{
	t = CTee();
	t.m_Tick = r[VR_TICK];
	t.m_Pos = vec2(r[VR_X], r[VR_Y]);
	t.m_Vel = vec2(r[VR_VEL_X] / 256.0f, r[VR_VEL_Y] / 256.0f);
	t.m_Direction = r[VR_DIRECTION];
	t.m_Jumped = r[VR_JUMPED];
	t.m_HookState = r[VR_HOOK_STATE];
	t.m_HookTick = r[VR_HOOK_TICK];
	t.m_HookPos = vec2(r[VR_HOOK_X], r[VR_HOOK_Y]);
	t.m_HookDir = vec2(r[VR_HOOK_DX] / 256.0f, r[VR_HOOK_DY] / 256.0f);
	t.m_Jumps = r[VR_JUMPS];
	t.m_JumpedTotal = r[VR_JUMPED_TOTAL];
	t.m_DeepFrozen = r[VR_FREEZE_END] == -1;
	t.m_FreezeTime = r[VR_FREEZE_END] > 0 ? std::max(r[VR_FREEZE_END] - r[VR_TICK], 0) : 0;
	t.m_FreezeStart = std::max(r[VR_FREEZE_START], 0);
	t.m_EndlessHook = (r[VR_FLAGS] & VERIFY_FLAG_ENDLESS_HOOK) != 0;
	t.m_EndlessJump = (r[VR_FLAGS] & VERIFY_FLAG_ENDLESS_JUMP) != 0;
	t.m_LiveFrozen = (r[VR_FLAGS] & VERIFY_FLAG_MOVEMENTS_DISABLED) != 0;
	t.m_TeleCheckpoint = std::max(r[VR_TELE_CHECKPOINT], 0);
	t.m_Started = true;
	t.m_StartTick = t.m_Tick;
	// snapshot'ta olmayan alanlar için tahmin
	t.m_CharPos = t.m_Pos;
	t.m_PrevPos = t.m_Pos - t.m_Vel;
	t.m_LeftWall = true;
	t.m_MoveRestrictions = Sim.m_pCol->GetMoveRestrictions(t.m_Pos);
}

// snapshot'ta görünmeyen durum aynı mı (ışın demeti tekilleştirme)
static bool SameHidden(const CTee &a, const CTee &b)
{
	return a.m_PrevPos == b.m_PrevPos && a.m_Colliding == b.m_Colliding && a.m_LeftWall == b.m_LeftWall &&
	       a.m_LastRefillJumps == b.m_LastRefillJumps && a.m_MoveRestrictions == b.m_MoveRestrictions &&
	       a.m_NewHook == b.m_NewHook && a.m_HookTeleBase == b.m_HookTeleBase && a.m_HookDir == b.m_HookDir &&
	       a.m_TeleCheckpoint == b.m_TeleCheckpoint && a.m_FreezeStart == b.m_FreezeStart;
}

struct SAim
{
	int x, y;
};

static void AddAim(std::vector<SAim> &v, int x, int y)
{
	if(x == 0 && y == 0)
		return;
	for(const SAim &a : v)
		if(a.x == x && a.y == y)
			return;
	v.push_back({x, y});
}

// eşleşen bir adayın nasıl üretildiği (zinciri geriye izlemek için)
struct SLink
{
	int m_Parent; // önceki satırın ışın demetindeki indeks
	SInput m_aIn[VERIFY_MAX_GAP];
	int m_aSpeed[VERIFY_MAX_GAP];
	int m_ForceOut;
};

struct CVerifier
{
	CSim m_Sim;
	std::vector<CTee> m_Beam, m_Next;
	std::vector<SLink> m_vNextLinks; // m_Next ile aynı sırada
	int m_Parent = 0;
	int32_t m_aBest[VR_NUM];
	int m_BestDiff = 0;
	float m_BestErr = 0;
	int m_aSpeed[VERIFY_MAX_GAP] = {}; // denenen tick başına hook_fire_speed (*100)
	int m_ForceOut = -1; // denenen ışınlayıcı çıkışı

	// bir aday girdi dizisini dener; eşleşirse durumu m_Next'e ekler
	void Try(const CTee &Start, const SInput *pIn, int Gap, const int32_t *pRow)
	{
		CTee t = Start;
		t.m_ForceRandom = m_ForceOut;
		for(int k = 0; k < Gap; k++)
		{
			if(m_aSpeed[k] > 0)
				t.m_Tuning.m_HookFireSpeed.Set(m_aSpeed[k]);
			m_Sim.Tick(t, pIn[k]);
		}
		int32_t o[VR_NUM] = {};
		Observe(t, o);
		int Diff = 0;
		for(int f = VR_FIRST_CMP; f < VR_END_CMP; f++)
			Diff += o[f] != pRow[f];
		if(!t.m_Alive)
			Diff += VR_NUM;
		if(Diff == 0)
		{
			t.m_ForceRandom = -1;
			for(const CTee &Other : m_Next)
				if(SameHidden(Other, t))
					return;
			SLink Link{};
			Link.m_Parent = m_Parent;
			std::copy(pIn, pIn + Gap, Link.m_aIn);
			std::copy(m_aSpeed, m_aSpeed + Gap, Link.m_aSpeed);
			Link.m_ForceOut = m_ForceOut;
			m_vNextLinks.push_back(Link);
			m_Next.push_back(t);
			return;
		}
		const float Err = std::abs((float)o[VR_X] - pRow[VR_X]) + std::abs((float)o[VR_Y] - pRow[VR_Y]) +
				  (std::abs((float)o[VR_VEL_X] - pRow[VR_VEL_X]) + std::abs((float)o[VR_VEL_Y] - pRow[VR_VEL_Y])) / 256.0f;
		if(Diff < m_BestDiff || (Diff == m_BestDiff && Err < m_BestErr))
		{
			m_BestDiff = Diff;
			m_BestErr = Err;
			std::memcpy(m_aBest, o, sizeof(o));
		}
	}

	// m_Beam'deki her durumdan tüm girdi dizilerini dener
	void Search(const int32_t *pPrev, const int32_t *pRow, int Gap, bool Wide)
	{
		std::vector<SAim> vAims;
		AddAim(vAims, pRow[VR_TARGET_X], pRow[VR_TARGET_Y]);
		if(Gap > 1)
		{
			AddAim(vAims, pPrev[VR_TARGET_X], pPrev[VR_TARGET_Y]);
			AddAim(vAims, (pPrev[VR_TARGET_X] + pRow[VR_TARGET_X]) / 2, (pPrev[VR_TARGET_Y] + pRow[VR_TARGET_Y]) / 2);
		}
		// ara tick'te atılan hook: yönü sonraki snapshot'ın hook yönünden
		if(pRow[VR_HOOK_DX] || pRow[VR_HOOK_DY])
		{
			AddAim(vAims, pRow[VR_HOOK_DX] * 4, pRow[VR_HOOK_DY] * 4);
			if(Wide)
			{
				const float Base = std::atan2((float)pRow[VR_HOOK_DY], (float)pRow[VR_HOOK_DX]);
				// 1/256'ya yuvarlanınca aynı yönü verebilecek açılar
				for(int s = -24; s <= 24; s++)
				{
					const float a = Base + s * 0.00012f;
					AddAim(vAims, round_to_int(std::cos(a) * 20000.0f), round_to_int(std::sin(a) * 20000.0f));
				}
				// gerçek fare hedefinin komşuları
				for(int dx = -2; dx <= 2; dx++)
					for(int dy = -2; dy <= 2; dy++)
						AddAim(vAims, pRow[VR_TARGET_X] + dx, pRow[VR_TARGET_Y] + dy);
			}
		}
		for(size_t b = 0; b < m_Beam.size(); b++)
		{
			const CTee &Start = m_Beam[b];
			m_Parent = (int)b;
			SInput aIn[VERIFY_MAX_GAP];
			const int Mid = Gap > 1 ? 3 * 2 * 2 * (int)vAims.size() : 1;
			for(int m = 0; m < Mid; m++)
				{
					if(Gap > 1)
					{
						int v = m;
						SInput In;
						In.m_Hook = (v % 2) ^ (pPrev[VR_HOOK_STATE] != HOOK_IDLE);
						v /= 2;
						In.m_Jump = (v % 2) ^ (pPrev[VR_JUMPED] & 1);
						v /= 2;
						const int aDirs[3] = {pRow[VR_DIRECTION], pPrev[VR_DIRECTION], 0};
						int d = aDirs[0];
						// {-1,0,1}'in tamamı, önce gözlenen yön
						const int Which = v % 3;
						v /= 3;
						if(Which == 1)
							d = aDirs[1] != aDirs[0] ? aDirs[1] : (aDirs[0] == 0 ? -1 : 0);
						else if(Which == 2)
						{
							const int b = aDirs[1] != aDirs[0] ? aDirs[1] : (aDirs[0] == 0 ? -1 : 0);
							d = -1;
							while(d == aDirs[0] || d == b)
								d++;
						}
						In.m_Direction = d;
						In.m_TargetX = vAims[v].x;
						In.m_TargetY = vAims[v].y;
						// 2'den büyük boşlukta ara tick'ler aynı girdiyi kullanır
						for(int k = 0; k < Gap - 1; k++)
							aIn[k] = In;
					}
					for(int Last = 0; Last < 4; Last++)
					{
						SInput &In = aIn[Gap - 1];
						In.m_Direction = pRow[VR_DIRECTION];
						In.m_TargetX = pRow[VR_TARGET_X];
						In.m_TargetY = pRow[VR_TARGET_Y];
						In.m_Hook = (Last % 2) ^ (pRow[VR_HOOK_STATE] != HOOK_IDLE);
						In.m_Jump = (Last / 2) ^ (pRow[VR_JUMPED] & 1);
						Try(Start, aIn, Gap, pRow);
						if(m_Next.size() >= VERIFY_BEAM)
							return;
					}
					// ilk eşleşmeden sonra aramayı çok uzatma
					if(!m_Next.empty() && m > Mid / 4)
						break;
				}
		}
	}
};

// snapshot satırından başlanabilecek durumlar (yeni bölümün ışın demeti)
static void RootStates(CSim &Sim, const int32_t *r, CTee *pOut)
{
	LoadRow(Sim, pOut[0], r);
	pOut[1] = pOut[0];
	pOut[1].m_PrevPos = pOut[1].m_Pos;
}

static void StepLink(CSim &Sim, CTee &t, const SInput &In, int Speed, int ForceOut)
{
	t.m_ForceRandom = ForceOut;
	if(Speed > 0)
		t.m_Tuning.m_HookFireSpeed.Set(Speed);
	Sim.Tick(t, In);
	t.m_ForceRandom = -1;
}

static void StoreInput(int32_t *o, const SInput &In)
{
	o[0] = In.m_Direction;
	o[1] = In.m_TargetX;
	o[2] = In.m_TargetY;
	o[3] = In.m_Jump;
	o[4] = In.m_Hook;
}

// rows: n*VR_NUM int32. hook_speed: n int32 (*100), her satırda geçerli hook_fire_speed (<=0: varsayılan).
// out_status[i] (i-1 -> i geçişi): 0 eşleşti, 1 eşleşmedi, 2 denenmedi (ilk satır veya boşluk > 4 tick).
// out_inputs: n*4*5 int32 (eşleşen geçişin tick başına girdileri). out_pred: n*VR_NUM (eşleşmeyende en yakın aday).
// Bölüm = bir snapshot'tan yüklenen satır + ardından gelen eşleşen satırlar. Girdiler bölüm sonundan geriye
// izlenir, yani bölümün tamamı kök durumdan sırayla oynatıldığında bütün satırları üretir.
// İsteğe bağlı (NULL olabilir):
//   out_state: n*4*STATE_DIM float, her tick'in girdisinden ÖNCEKİ durum (ts_get_state düzeni)
//   out_meta:  n*4*2 int32, tick başına (hook_fire_speed*100, zorlanan ışınlayıcı çıkışı / -1)
//   out_root:  n int8, bölüm kök satırında kullanılan kök durum (0/1), diğer satırlarda -1
API int ts_verify_fields() { return VR_NUM; }

API void ts_verify(void *m, const int32_t *rows, const int32_t *hook_speed, int n, uint8_t *out_status, int32_t *out_inputs, int32_t *out_pred,
	float *out_state, int32_t *out_meta, int8_t *out_root)
{
	CVerifier V;
	V.m_Sim.m_pCol = &((CMapHandle *)m)->m_Col;
	std::memset(out_inputs, 0, sizeof(int32_t) * (size_t)n * VERIFY_MAX_GAP * 5);
	std::memcpy(out_pred, rows, sizeof(int32_t) * (size_t)n * VR_NUM);

	size_t Outs = 0;
	for(const auto &Entry : V.m_Sim.m_pCol->m_TeleOuts)
		Outs = std::max(Outs, Entry.second.size());
	for(const auto &Entry : V.m_Sim.m_pCol->m_TeleCheckOuts)
		Outs = std::max(Outs, Entry.second.size());
	const int MaxOuts = Outs > 1 ? (int)std::min(Outs, (size_t)64) : 0;

	if(out_state)
		std::memset(out_state, 0, sizeof(float) * (size_t)n * VERIFY_MAX_GAP * STATE_DIM);
	if(out_meta)
		std::memset(out_meta, 0, sizeof(int32_t) * (size_t)n * VERIFY_MAX_GAP * 2);
	if(out_root)
		std::memset(out_root, -1, (size_t)n);

	CTee aRoot[2];
	int RootRow = -1;
	std::vector<std::vector<SLink>> vHist; // vHist[k]: RootRow + 1 + k satırının adayları

	// açık bölümü kapatır: zinciri geriye izle, sonra kökten ileri oynatıp girdileri yaz
	auto Flush = [&]() {
		if(RootRow < 0)
			return;
		std::vector<const SLink *> vChain(vHist.size());
		int Idx = 0;
		for(size_t k = vHist.size(); k-- > 0;)
		{
			vChain[k] = &vHist[k][Idx];
			Idx = vChain[k]->m_Parent;
		}
		if(out_root)
			out_root[RootRow] = (int8_t)Idx;
		CTee t = aRoot[Idx];
		for(size_t k = 0; k < vChain.size(); k++)
		{
			const int i = RootRow + 1 + (int)k;
			const int Gap = rows[(size_t)i * VR_NUM + VR_TICK] - rows[(size_t)(i - 1) * VR_NUM + VR_TICK];
			for(int g = 0; g < Gap; g++)
			{
				const size_t At = (size_t)i * VERIFY_MAX_GAP + g;
				const SLink &L = *vChain[k];
				StoreInput(out_inputs + At * 5, L.m_aIn[g]);
				if(out_state)
					FillState(*V.m_Sim.m_pCol, t, out_state + At * STATE_DIM);
				if(out_meta)
				{
					out_meta[At * 2] = L.m_aSpeed[g];
					out_meta[At * 2 + 1] = L.m_ForceOut;
				}
				StepLink(V.m_Sim, t, L.m_aIn[g], L.m_aSpeed[g], L.m_ForceOut);
			}
		}
		vHist.clear();
	};

	auto Resync = [&](int i) {
		Flush();
		RootStates(V.m_Sim, rows + (size_t)i * VR_NUM, aRoot);
		V.m_Beam.assign(aRoot, aRoot + 2);
		RootRow = i;
	};

	for(int i = 0; i < n; i++)
	{
		const int32_t *pRow = rows + (size_t)i * VR_NUM;
		const int Gap = i ? pRow[VR_TICK] - pRow[-VR_NUM + VR_TICK] : 0;
		if(i == 0 || Gap < 1 || Gap > VERIFY_MAX_GAP)
		{
			out_status[i] = 2;
			Resync(i);
			continue;
		}
		const int32_t *pPrev = pRow - VR_NUM;

		V.m_Next.clear();
		V.m_vNextLinks.clear();
		V.m_BestDiff = 1 << 20;
		V.m_BestErr = 1e30f;
		// Tune mesajının hangi tick'te geçerli olduğu kesin değil: önce bu satırın değeri,
		// tutmazsa komşu mesajların değerleri tick tick denenir.
		// Ayrıca ±0.01: sunucunun gerçek değeri mesajdakinden bu kadar farklı olabiliyor
		// (yalnızca yuvarlama sınırındaki hook konumlarını etkiler).
		const int Cur = hook_speed[i] > 0 ? hook_speed[i] : 8000;
		const int Prev = hook_speed[i - 1] > 0 ? hook_speed[i - 1] : Cur;
		const int Next = i + 1 < n && hook_speed[i + 1] > 0 ? hook_speed[i + 1] : Cur;
		const int aAlt[5] = {Cur, Cur - 1, Cur + 1, Prev, Next};
		for(int Mask = 0; Mask < 25 && V.m_Next.empty(); Mask++)
		{
			const int First = aAlt[Mask % 5], Last = aAlt[Mask / 5];
			if(Mask && ((First == Cur && Last == Cur) || (Gap == 1 && Mask % 5)))
				continue;
			std::fill(V.m_aSpeed, V.m_aSpeed + VERIFY_MAX_GAP, First);
			V.m_aSpeed[Gap - 1] = Last;
			V.Search(pPrev, pRow, Gap, false);
			// geniş arama pahalı: yalnızca asıl değer ve ±0.01 için
			if(V.m_Next.empty() && (Mask == 0 || Mask == 6 || Mask == 12))
				V.Search(pPrev, pRow, Gap, true);
		}

		// birden çok ışınlayıcı çıkışı: sunucunun seçtiği çıkışı sırayla dene
		std::fill(V.m_aSpeed, V.m_aSpeed + VERIFY_MAX_GAP, Cur);
		for(int Out = 0; Out < MaxOuts && V.m_Next.empty(); Out++)
		{
			V.m_ForceOut = Out;
			V.Search(pPrev, pRow, Gap, false);
		}
		V.m_ForceOut = -1;

		if(!V.m_Next.empty())
		{
			out_status[i] = 0;
			vHist.push_back(V.m_vNextLinks);
			V.m_Beam = V.m_Next;
		}
		else
		{
			out_status[i] = 1;
			std::memcpy(out_pred + (size_t)i * VR_NUM, V.m_aBest, sizeof(V.m_aBest));
			Resync(i);
		}
	}
	Flush();
}

// Tek bir bölümü yalnızca kök satırdan ve girdilerden yeniden oynatır.
// inputs: ticks*5, meta: ticks*2. out_obs: ticks*VR_NUM (her tick'ten SONRAKİ snapshot alanları).
API void ts_replay(void *m, const int32_t *root_row, int variant, int ticks, const int32_t *inputs, const int32_t *meta, int32_t *out_obs)
{
	CSim Sim;
	Sim.m_pCol = &((CMapHandle *)m)->m_Col;
	CTee aRoot[2];
	RootStates(Sim, root_row, aRoot);
	CTee t = aRoot[variant != 0];
	for(int k = 0; k < ticks; k++)
	{
		const int32_t *p = inputs + (size_t)k * 5;
		const SInput In{p[0], p[1], p[2], p[3], p[4]};
		StepLink(Sim, t, In, meta[k * 2], meta[k * 2 + 1]);
		int32_t *o = out_obs + (size_t)k * VR_NUM;
		std::memset(o, 0, sizeof(int32_t) * VR_NUM);
		Observe(t, o);
	}
}
