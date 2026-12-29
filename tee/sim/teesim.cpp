// teesim.cpp - standalone, headless port of DDNet solo character physics.
//
// Ported from DDNet (https://github.com/ddnet/ddnet), files:
//   src/game/gamecore.cpp, src/game/collision.cpp, src/game/server/entities/character.cpp
// DDNet/Teeworlds code is (c) Magnus Auvinen and DDNet contributors, zlib-style license.
//
// Goal: bit-exact reproduction of a single solo tee on a DDNet map (no other players,
// no weapons, no switch/tune layers). Float expressions are copied literally so the
// compiler produces the same arithmetic. Do NOT build with -ffast-math.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <vector>

#if defined(_WIN32)
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif

// ---------------------------------------------------------------- base/math
constexpr float pi = 3.1415926535897932384626433f;
constexpr int SERVER_TICK_SPEED = 50;

constexpr int round_truncate(float f)
{
	constexpr float imin = (float)std::numeric_limits<int>::min();
	return f >= imin && f < -imin ? (int)f : std::numeric_limits<int>::min();
}
constexpr int round_to_int(float f)
{
	return f > 0 ? round_truncate(f + 0.5f) : round_truncate(f - 0.5f);
}
template<typename T, typename TB>
constexpr T mix(const T a, const T b, TB amount)
{
	return a + (b - a) * amount;
}
template<typename T>
constexpr T absolute(T a) { return a < T() ? -a : a; }

// ---------------------------------------------------------------- base/vmath
struct vec2
{
	float x = 0, y = 0;
	constexpr vec2() = default;
	constexpr vec2(float nx, float ny) : x(nx), y(ny) {}
	constexpr vec2 operator-() const { return vec2(-x, -y); }
	constexpr vec2 operator-(const vec2 &v) const { return vec2(x - v.x, y - v.y); }
	constexpr vec2 operator+(const vec2 &v) const { return vec2(x + v.x, y + v.y); }
	constexpr vec2 operator*(const float r) const { return vec2(x * r, y * r); }
	constexpr vec2 operator/(const float r) const { return vec2(x / r, y / r); }
	constexpr vec2 &operator+=(const vec2 &v) { x += v.x; y += v.y; return *this; }
	constexpr vec2 &operator-=(const vec2 &v) { x -= v.x; y -= v.y; return *this; }
	constexpr vec2 &operator*=(const float r) { x *= r; y *= r; return *this; }
	constexpr bool operator==(const vec2 &v) const { return x == v.x && y == v.y; }
	constexpr bool operator!=(const vec2 &v) const { return x != v.x || y != v.y; }
};
constexpr float dot(const vec2 a, const vec2 &b) { return a.x * b.x + a.y * b.y; }
inline float length(const vec2 &a) { return std::sqrt(dot(a, a)); }
inline float distance(const vec2 a, const vec2 &b) { return length(a - b); }
inline vec2 normalize(const vec2 &v)
{
	float divisor = length(v);
	if(divisor == 0.0f)
		return vec2(0.0f, 0.0f);
	float l = 1.0f / divisor;
	return vec2(v.x * l, v.y * l);
}
inline vec2 direction(float angle) { return vec2(std::cos(angle), std::sin(angle)); }

// ---------------------------------------------------------------- tuning (fixed point like CTuneParam)
class CTuneParam
{
	int m_Value;

public:
	int Get() const { return m_Value; }
	void Set(int Fixed) { m_Value = Fixed; } // ağdan gelen *100 değer
	CTuneParam &operator=(float v)
	{
		const float Fixed = v * 100.0f;
		if(Fixed >= static_cast<float>(std::numeric_limits<int>::min()) && Fixed < static_cast<float>(std::numeric_limits<int>::max()))
			m_Value = static_cast<int>(Fixed);
		else
			m_Value = std::numeric_limits<int>::min();
		return *this;
	}
	operator float() const { return m_Value / 100.0f; }
};

struct CTuningParams
{
	CTuneParam m_GroundControlSpeed, m_GroundControlAccel, m_GroundFriction, m_GroundJumpImpulse,
		m_AirJumpImpulse, m_AirControlSpeed, m_AirControlAccel, m_AirFriction, m_HookLength,
		m_HookFireSpeed, m_HookDragAccel, m_HookDragSpeed, m_Gravity, m_VelrampStart, m_VelrampRange,
		m_VelrampCurvature, m_HookDuration, m_GroundElasticityX, m_GroundElasticityY;
	CTuningParams()
	{
		m_GroundControlSpeed = 10.0f;
		m_GroundControlAccel = 100.0f / (float)SERVER_TICK_SPEED;
		m_GroundFriction = 0.5f;
		m_GroundJumpImpulse = 13.2f;
		m_AirJumpImpulse = 12.0f;
		m_AirControlSpeed = 250.0f / (float)SERVER_TICK_SPEED;
		m_AirControlAccel = 1.5f;
		m_AirFriction = 0.95f;
		m_HookLength = 380.0f;
		m_HookFireSpeed = 80.0f;
		m_HookDragAccel = 3.0f;
		m_HookDragSpeed = 15.0f;
		m_Gravity = 0.5f;
		m_VelrampStart = 550;
		m_VelrampRange = 2000;
		m_VelrampCurvature = 1.4f;
		m_HookDuration = 1.25f;
		m_GroundElasticityX = 0;
		m_GroundElasticityY = 0;
	}
};

// ---------------------------------------------------------------- tile constants (game/mapitems.h)
enum
{
	TILE_AIR = 0, TILE_SOLID = 1, TILE_DEATH = 2, TILE_NOHOOK = 3, TILE_NOLASER = 4,
	TILE_THROUGH_CUT = 5, TILE_THROUGH = 6, TILE_FREEZE = 9, TILE_TELEINEVIL = 10, TILE_UNFREEZE = 11,
	TILE_DFREEZE = 12, TILE_DUNFREEZE = 13, TILE_TELEINWEAPON = 14, TILE_TELEINHOOK = 15, TILE_WALLJUMP = 16,
	TILE_EHOOK_ENABLE = 17, TILE_EHOOK_DISABLE = 18, TILE_TELEIN = 26, TILE_TELEOUT = 27,
	TILE_SPEED_BOOST_OLD = 28, TILE_SPEED_BOOST = 29, TILE_TELECHECK = 29, TILE_TELECHECKOUT = 30,
	TILE_TELECHECKIN = 31, TILE_REFILL_JUMPS = 32, TILE_START = 33, TILE_FINISH = 34,
	TILE_STOP = 60, TILE_STOPS = 61, TILE_STOPA = 62, TILE_TELECHECKINEVIL = 63,
	TILE_THROUGH_ALL = 66, TILE_THROUGH_DIR = 67, TILE_UNLIMITED_JUMPS_DISABLE = 89,
	TILE_UNLIMITED_JUMPS_ENABLE = 105, TILE_TELE_LASER_DISABLE = 129, TILE_LFREEZE = 144, TILE_LUNFREEZE = 145,
};
enum
{
	TILEFLAG_XFLIP = 1, TILEFLAG_YFLIP = 2, TILEFLAG_ROTATE = 8,
	ROTATION_0 = 0, ROTATION_90 = TILEFLAG_ROTATE, ROTATION_180 = (TILEFLAG_XFLIP | TILEFLAG_YFLIP),
	ROTATION_270 = (TILEFLAG_XFLIP | TILEFLAG_YFLIP | TILEFLAG_ROTATE),
};
enum
{
	CANTMOVE_LEFT = 1 << 0, CANTMOVE_RIGHT = 1 << 1, CANTMOVE_UP = 1 << 2, CANTMOVE_DOWN = 1 << 3,
};
enum
{
	HOOK_RETRACTED = -1, HOOK_IDLE = 0, HOOK_RETRACT_START = 1, HOOK_RETRACT_END = 3, HOOK_FLYING, HOOK_GRABBED,
};
enum
{
	COREEVENT_GROUND_JUMP = 0x01, COREEVENT_AIR_JUMP = 0x02, COREEVENT_HOOK_LAUNCH = 0x04,
	COREEVENT_HOOK_ATTACH_PLAYER = 0x08, COREEVENT_HOOK_ATTACH_GROUND = 0x10, COREEVENT_HOOK_HIT_NOHOOK = 0x20,
	COREEVENT_HOOK_RETRACT = 0x40,
};

vec2 ClampVel(int MoveRestriction, vec2 Vel)
{
	if(Vel.x > 0 && (MoveRestriction & CANTMOVE_RIGHT))
		Vel.x = 0;
	if(Vel.x < 0 && (MoveRestriction & CANTMOVE_LEFT))
		Vel.x = 0;
	if(Vel.y > 0 && (MoveRestriction & CANTMOVE_DOWN))
		Vel.y = 0;
	if(Vel.y < 0 && (MoveRestriction & CANTMOVE_UP))
		Vel.y = 0;
	return Vel;
}

template<typename T>
inline T SaturatedAdd(T Min, T Max, T Current, T Modifier)
{
	if(Modifier < 0)
	{
		if(Current < Min)
			return Current;
		Current += Modifier;
		if(Current < Min)
			Current = Min;
		return Current;
	}
	else
	{
		if(Current > Max)
			return Current;
		Current += Modifier;
		if(Current > Max)
			Current = Max;
		return Current;
	}
}

float VelocityRamp(float Value, float Start, float Range, float Curvature)
{
	if(Value < Start)
		return 1.0f;
	return 1.0f / std::pow(Curvature, (Value - Start) / Range);
}

// ---------------------------------------------------------------- collision (game/collision.cpp)
struct CTile
{
	uint8_t m_Index, m_Flags;
};
struct CTeleTile
{
	uint8_t m_Number, m_Type;
};
struct CSpeedupTile
{
	uint8_t m_Force, m_MaxSpeed, m_Type;
	int16_t m_Angle;
};

struct CCollision
{
	int m_Width = 0, m_Height = 0;
	std::vector<CTile> m_Tiles, m_Front;
	std::vector<CTeleTile> m_Tele;
	std::vector<CSpeedupTile> m_Speedup;
	bool m_HasFront = false, m_HasTele = false, m_HasSpeedup = false;
	std::map<int, std::vector<vec2>> m_TeleIns, m_TeleOuts, m_TeleCheckOuts, m_TeleOthers;
	vec2 m_Spawn;

	const CTile *pTiles() const { return m_Tiles.data(); }
	const CTile *pFront() const { return m_HasFront ? m_Front.data() : nullptr; }
	const CTeleTile *pTele() const { return m_HasTele ? m_Tele.data() : nullptr; }
	const CSpeedupTile *pSpeedup() const { return m_HasSpeedup ? m_Speedup.data() : nullptr; }

	void InitTele()
	{
		if(!m_HasTele)
			return;
		for(int i = 0; i < m_Width * m_Height; i++)
		{
			const unsigned char Number = m_Tele[i].m_Number;
			const unsigned char Type = m_Tele[i].m_Type;
			if(Number && Type)
			{
				const vec2 TelePos = vec2(i % m_Width * 32.0f + 16.0f, i / m_Width * 32.0f + 16.0f);
				if(Type == TILE_TELEIN)
					m_TeleIns[Number - 1].push_back(TelePos);
				else if(Type == TILE_TELEOUT)
					m_TeleOuts[Number - 1].push_back(TelePos);
				else if(Type == TILE_TELECHECKOUT)
					m_TeleCheckOuts[Number - 1].push_back(TelePos);
				else
					m_TeleOthers[Number - 1].push_back(TelePos);
			}
		}
	}
	const std::vector<vec2> &TeleOuts(int Number) { return m_TeleOuts[Number]; }
	const std::vector<vec2> &TeleCheckOuts(int Number) { return m_TeleCheckOuts[Number]; }

	bool CheckPoint(float x, float y) const { return IsSolid(round_to_int(x), round_to_int(y)); }
	bool CheckPoint(vec2 Pos) const { return CheckPoint(Pos.x, Pos.y); }
	int GetCollisionAt(float x, float y) const { return GetTile(round_to_int(x), round_to_int(y)); }
	int GetFrontCollisionAt(float x, float y) const { return GetFrontTile(round_to_int(x), round_to_int(y)); }
	int GetWidth() const { return m_Width; }
	int GetHeight() const { return m_Height; }

	int GetTile(int x, int y) const
	{
		int Nx = std::clamp(x / 32, 0, m_Width - 1);
		int Ny = std::clamp(y / 32, 0, m_Height - 1);
		const int Index = Ny * m_Width + Nx;
		if(m_Tiles[Index].m_Index >= TILE_SOLID && m_Tiles[Index].m_Index <= TILE_NOLASER)
			return m_Tiles[Index].m_Index;
		return 0;
	}
	int GetFrontTile(int x, int y) const
	{
		if(!m_HasFront)
			return 0;
		int Nx = std::clamp(x / 32, 0, m_Width - 1);
		int Ny = std::clamp(y / 32, 0, m_Height - 1);
		if(m_Front[Ny * m_Width + Nx].m_Index == TILE_DEATH || m_Front[Ny * m_Width + Nx].m_Index == TILE_NOLASER)
			return m_Front[Ny * m_Width + Nx].m_Index;
		return 0;
	}
	int IsSolid(int x, int y) const
	{
		const int Index = GetTile(x, y);
		return Index == TILE_SOLID || Index == TILE_NOHOOK;
	}
	int GetPureMapIndex(float x, float y) const
	{
		int Nx = std::clamp(round_to_int(x) / 32, 0, m_Width - 1);
		int Ny = std::clamp(round_to_int(y) / 32, 0, m_Height - 1);
		return Ny * m_Width + Nx;
	}
	int GetPureMapIndex(vec2 Pos) const { return GetPureMapIndex(Pos.x, Pos.y); }

	bool IsThrough(int x, int y, int OffsetX, int OffsetY, vec2 Pos0, vec2 Pos1) const
	{
		const CTile *m_pFront = pFront();
		const int Index = GetPureMapIndex(x, y);
		if(m_pFront && (m_pFront[Index].m_Index == TILE_THROUGH_ALL || m_pFront[Index].m_Index == TILE_THROUGH_CUT))
			return true;
		if(m_pFront && m_pFront[Index].m_Index == TILE_THROUGH_DIR && ((m_pFront[Index].m_Flags == ROTATION_0 && Pos0.y > Pos1.y) || (m_pFront[Index].m_Flags == ROTATION_90 && Pos0.x < Pos1.x) || (m_pFront[Index].m_Flags == ROTATION_180 && Pos0.y < Pos1.y) || (m_pFront[Index].m_Flags == ROTATION_270 && Pos0.x > Pos1.x)))
			return true;
		const int OffsetIndex = GetPureMapIndex(x + OffsetX, y + OffsetY);
		return m_Tiles[OffsetIndex].m_Index == TILE_THROUGH || (m_pFront && m_pFront[OffsetIndex].m_Index == TILE_THROUGH);
	}
	bool IsHookBlocker(int x, int y, vec2 Pos0, vec2 Pos1) const
	{
		const CTile *m_pTiles = pTiles();
		const CTile *m_pFront = pFront();
		const int Index = GetPureMapIndex(x, y);
		if(m_pTiles[Index].m_Index == TILE_THROUGH_ALL || (m_pFront && m_pFront[Index].m_Index == TILE_THROUGH_ALL))
			return true;
		if(m_pTiles[Index].m_Index == TILE_THROUGH_DIR && ((m_pTiles[Index].m_Flags == ROTATION_0 && Pos0.y < Pos1.y) ||
									  (m_pTiles[Index].m_Flags == ROTATION_90 && Pos0.x > Pos1.x) ||
									  (m_pTiles[Index].m_Flags == ROTATION_180 && Pos0.y > Pos1.y) ||
									  (m_pTiles[Index].m_Flags == ROTATION_270 && Pos0.x < Pos1.x)))
			return true;
		if(m_pFront && m_pFront[Index].m_Index == TILE_THROUGH_DIR && ((m_pFront[Index].m_Flags == ROTATION_0 && Pos0.y < Pos1.y) || (m_pFront[Index].m_Flags == ROTATION_90 && Pos0.x > Pos1.x) || (m_pFront[Index].m_Flags == ROTATION_180 && Pos0.y > Pos1.y) || (m_pFront[Index].m_Flags == ROTATION_270 && Pos0.x < Pos1.x)))
			return true;
		return false;
	}

	int IsTeleport(int Index) const
	{
		if(Index < 0 || !m_HasTele)
			return 0;
		if(m_Tele[Index].m_Type == TILE_TELEIN)
			return m_Tele[Index].m_Number;
		return 0;
	}
	int IsEvilTeleport(int Index) const
	{
		if(Index < 0 || !m_HasTele)
			return 0;
		if(m_Tele[Index].m_Type == TILE_TELEINEVIL)
			return m_Tele[Index].m_Number;
		return 0;
	}
	bool IsCheckTeleport(int Index) const
	{
		if(Index < 0 || !m_HasTele)
			return false;
		return m_Tele[Index].m_Type == TILE_TELECHECKIN;
	}
	bool IsCheckEvilTeleport(int Index) const
	{
		if(Index < 0 || !m_HasTele)
			return false;
		return m_Tele[Index].m_Type == TILE_TELECHECKINEVIL;
	}
	int IsTeleCheckpoint(int Index) const
	{
		if(Index < 0 || !m_HasTele)
			return 0;
		if(m_Tele[Index].m_Type == TILE_TELECHECK)
			return m_Tele[Index].m_Number;
		return 0;
	}
	int IsTeleportHook(int Index) const
	{
		if(Index < 0 || !m_HasTele)
			return 0;
		if(m_Tele[Index].m_Type == TILE_TELEINHOOK)
			return m_Tele[Index].m_Number;
		return 0;
	}
	bool IsSpeedup(int Index) const { return m_HasSpeedup && m_Speedup[Index].m_Force > 0; }
	void GetSpeedup(int Index, vec2 *pDir, int *pForce, int *pMaxSpeed, int *pType) const
	{
		if(Index < 0 || !m_HasSpeedup)
			return;
		float Angle = m_Speedup[Index].m_Angle * (pi / 180.0f);
		*pForce = m_Speedup[Index].m_Force;
		*pType = m_Speedup[Index].m_Type;
		*pDir = direction(Angle);
		if(pMaxSpeed)
			*pMaxSpeed = m_Speedup[Index].m_MaxSpeed;
	}

	int GetTileIndex(int Index) const { return Index < 0 ? 0 : m_Tiles[Index].m_Index; }
	int GetFrontTileIndex(int Index) const { return (Index < 0 || !m_HasFront) ? 0 : m_Front[Index].m_Index; }
	int GetTileFlags(int Index) const { return Index < 0 ? 0 : m_Tiles[Index].m_Flags; }
	int GetFrontTileFlags(int Index) const { return (Index < 0 || !m_HasFront) ? 0 : m_Front[Index].m_Flags; }

	bool TileExistsNext(int Index) const
	{
		if(Index < 0)
			return false;
		const CTile *m_pTiles = pTiles();
		const CTile *m_pFront = pFront();
		int TileOnTheLeft = (Index - 1 > 0) ? Index - 1 : Index;
		int TileOnTheRight = (Index + 1 < m_Width * m_Height) ? Index + 1 : Index;
		int TileBelow = (Index + m_Width < m_Width * m_Height) ? Index + m_Width : Index;
		int TileAbove = (Index - m_Width > 0) ? Index - m_Width : Index;
		if((m_pTiles[TileOnTheRight].m_Index == TILE_STOP && m_pTiles[TileOnTheRight].m_Flags == ROTATION_270) || (m_pTiles[TileOnTheLeft].m_Index == TILE_STOP && m_pTiles[TileOnTheLeft].m_Flags == ROTATION_90))
			return true;
		if((m_pTiles[TileBelow].m_Index == TILE_STOP && m_pTiles[TileBelow].m_Flags == ROTATION_0) || (m_pTiles[TileAbove].m_Index == TILE_STOP && m_pTiles[TileAbove].m_Flags == ROTATION_180))
			return true;
		if(m_pTiles[TileOnTheRight].m_Index == TILE_STOPA || m_pTiles[TileOnTheLeft].m_Index == TILE_STOPA || ((m_pTiles[TileOnTheRight].m_Index == TILE_STOPS || m_pTiles[TileOnTheLeft].m_Index == TILE_STOPS)))
			return true;
		if(m_pTiles[TileBelow].m_Index == TILE_STOPA || m_pTiles[TileAbove].m_Index == TILE_STOPA || ((m_pTiles[TileBelow].m_Index == TILE_STOPS || m_pTiles[TileAbove].m_Index == TILE_STOPS) && (m_pTiles[TileBelow].m_Flags | ROTATION_180 | ROTATION_0)))
			return true;
		if(m_pFront)
		{
			if(m_pFront[TileOnTheRight].m_Index == TILE_STOPA || m_pFront[TileOnTheLeft].m_Index == TILE_STOPA || ((m_pFront[TileOnTheRight].m_Index == TILE_STOPS || m_pFront[TileOnTheLeft].m_Index == TILE_STOPS)))
				return true;
			if(m_pFront[TileBelow].m_Index == TILE_STOPA || m_pFront[TileAbove].m_Index == TILE_STOPA || ((m_pFront[TileBelow].m_Index == TILE_STOPS || m_pFront[TileAbove].m_Index == TILE_STOPS) && (m_pFront[TileBelow].m_Flags | ROTATION_180 | ROTATION_0)))
				return true;
			if((m_pFront[TileOnTheRight].m_Index == TILE_STOP && m_pFront[TileOnTheRight].m_Flags == ROTATION_270) || (m_pFront[TileOnTheLeft].m_Index == TILE_STOP && m_pFront[TileOnTheLeft].m_Flags == ROTATION_90))
				return true;
			if((m_pFront[TileBelow].m_Index == TILE_STOP && m_pFront[TileBelow].m_Flags == ROTATION_0) || (m_pFront[TileAbove].m_Index == TILE_STOP && m_pFront[TileAbove].m_Flags == ROTATION_180))
				return true;
		}
		return false;
	}
	bool TileExists(int Index) const
	{
		if(Index < 0)
			return false;
		const CTile *m_pTiles = pTiles();
		const CTile *m_pFront = pFront();
		const CTeleTile *m_pTele = pTele();
		const CSpeedupTile *m_pSpeedup = pSpeedup();
		if((m_pTiles[Index].m_Index >= TILE_FREEZE && m_pTiles[Index].m_Index <= TILE_TELE_LASER_DISABLE) || (m_pTiles[Index].m_Index >= TILE_LFREEZE && m_pTiles[Index].m_Index <= TILE_LUNFREEZE))
			return true;
		if(m_pFront && ((m_pFront[Index].m_Index >= TILE_FREEZE && m_pFront[Index].m_Index <= TILE_TELE_LASER_DISABLE) || (m_pFront[Index].m_Index >= TILE_LFREEZE && m_pFront[Index].m_Index <= TILE_LUNFREEZE)))
			return true;
		if(m_pTele && (m_pTele[Index].m_Type == TILE_TELEIN || m_pTele[Index].m_Type == TILE_TELEINEVIL || m_pTele[Index].m_Type == TILE_TELECHECKINEVIL || m_pTele[Index].m_Type == TILE_TELECHECK || m_pTele[Index].m_Type == TILE_TELECHECKIN))
			return true;
		if(m_pSpeedup && m_pSpeedup[Index].m_Force > 0)
			return true;
		return TileExistsNext(Index);
	}
	static int TileIndexFromCoord(float Coord, int Size)
	{
		if(!(Coord > 0.0f))
			return 0;
		return (int)std::min((double)Coord / 32.0, (double)(Size - 1));
	}
	int GetMapIndex(vec2 Pos) const
	{
		int Nx = TileIndexFromCoord(Pos.x, m_Width);
		int Ny = TileIndexFromCoord(Pos.y, m_Height);
		int Index = Ny * m_Width + Nx;
		if(TileExists(Index))
			return Index;
		return -1;
	}
	void GetMapIndices(vec2 PrevPos, vec2 Pos, std::vector<int> &vIndices) const
	{
		vIndices.clear();
		float d = distance(PrevPos, Pos);
		int End(d + 1);
		if(!d)
		{
			int Nx = std::clamp((int)Pos.x / 32, 0, m_Width - 1);
			int Ny = std::clamp((int)Pos.y / 32, 0, m_Height - 1);
			int Index = Ny * m_Width + Nx;
			if(TileExists(Index))
				vIndices.push_back(Index);
			return;
		}
		int LastIndex = 0;
		for(int i = 0; i < End; i++)
		{
			float a = i / d;
			vec2 Tmp = mix(PrevPos, Pos, a);
			int Nx = std::clamp((int)Tmp.x / 32, 0, m_Width - 1);
			int Ny = std::clamp((int)Tmp.y / 32, 0, m_Height - 1);
			int Index = Ny * m_Width + Nx;
			if(TileExists(Index) && LastIndex != Index)
			{
				vIndices.push_back(Index);
				LastIndex = Index;
			}
		}
	}

	static int GetMoveRestrictionsRaw(int Direction, int Tile, int Flags)
	{
		(void)Direction;
		Flags = Flags & (TILEFLAG_XFLIP | TILEFLAG_YFLIP | TILEFLAG_ROTATE);
		switch(Tile)
		{
		case TILE_STOP:
			switch(Flags)
			{
			case ROTATION_0: return CANTMOVE_DOWN;
			case ROTATION_90: return CANTMOVE_LEFT;
			case ROTATION_180: return CANTMOVE_UP;
			case ROTATION_270: return CANTMOVE_RIGHT;
			case TILEFLAG_YFLIP ^ ROTATION_0: return CANTMOVE_UP;
			case TILEFLAG_YFLIP ^ ROTATION_90: return CANTMOVE_RIGHT;
			case TILEFLAG_YFLIP ^ ROTATION_180: return CANTMOVE_DOWN;
			case TILEFLAG_YFLIP ^ ROTATION_270: return CANTMOVE_LEFT;
			}
			break;
		case TILE_STOPS:
			switch(Flags)
			{
			case ROTATION_0:
			case ROTATION_180:
			case TILEFLAG_YFLIP ^ ROTATION_0:
			case TILEFLAG_YFLIP ^ ROTATION_180:
				return CANTMOVE_DOWN | CANTMOVE_UP;
			case ROTATION_90:
			case ROTATION_270:
			case TILEFLAG_YFLIP ^ ROTATION_90:
			case TILEFLAG_YFLIP ^ ROTATION_270:
				return CANTMOVE_LEFT | CANTMOVE_RIGHT;
			}
			break;
		case TILE_STOPA:
			return CANTMOVE_LEFT | CANTMOVE_RIGHT | CANTMOVE_UP | CANTMOVE_DOWN;
		}
		return 0;
	}
	static int GetMoveRestrictionsMask(int Direction)
	{
		switch(Direction)
		{
		case 1: return CANTMOVE_RIGHT;
		case 2: return CANTMOVE_DOWN;
		case 3: return CANTMOVE_LEFT;
		case 4: return CANTMOVE_UP;
		default: return 0;
		}
	}
	static int GetMoveRestrictionsDir(int Direction, int Tile, int Flags)
	{
		int Result = GetMoveRestrictionsRaw(Direction, Tile, Flags);
		if(Direction == 0 && Tile == TILE_STOP)
			return Result;
		return Result & GetMoveRestrictionsMask(Direction);
	}
	int GetMoveRestrictions(vec2 Pos, float Distance = 18.0f, int OverrideCenterTileIndex = -1) const
	{
		static const vec2 DIRECTIONS[5] = {vec2(0, 0), vec2(1, 0), vec2(0, 1), vec2(-1, 0), vec2(0, -1)};
		int Restrictions = 0;
		for(int d = 0; d < 5; d++)
		{
			vec2 ModPos = Pos + DIRECTIONS[d] * Distance;
			int ModMapIndex = GetPureMapIndex(ModPos);
			if(d == 0 && OverrideCenterTileIndex >= 0)
				ModMapIndex = OverrideCenterTileIndex;
			for(int Front = 0; Front < 2; Front++)
			{
				int Tile, Flags;
				if(!Front)
				{
					Tile = GetTileIndex(ModMapIndex);
					Flags = GetTileFlags(ModMapIndex);
				}
				else
				{
					Tile = GetFrontTileIndex(ModMapIndex);
					Flags = GetFrontTileFlags(ModMapIndex);
				}
				Restrictions |= GetMoveRestrictionsDir(d, Tile, Flags);
			}
		}
		return Restrictions;
	}

	static void ThroughOffset(vec2 Pos0, vec2 Pos1, int *pOffsetX, int *pOffsetY)
	{
		float x = Pos0.x - Pos1.x;
		float y = Pos0.y - Pos1.y;
		if(absolute(x) > absolute(y))
		{
			*pOffsetX = x < 0 ? -32 : 32;
			*pOffsetY = 0;
		}
		else
		{
			*pOffsetX = 0;
			*pOffsetY = y < 0 ? -32 : 32;
		}
	}

	int IntersectLineTeleHook(vec2 Pos0, vec2 Pos1, vec2 *pOutCollision, vec2 *pOutBeforeCollision, int *pTeleNr) const
	{
		float Distance = distance(Pos0, Pos1);
		int End(Distance + 1);
		vec2 Last = Pos0;
		int dx = 0, dy = 0;
		ThroughOffset(Pos0, Pos1, &dx, &dy);
		for(int i = 0; i <= End; i++)
		{
			float a = i / (float)End;
			vec2 Pos = mix(Pos0, Pos1, a);
			int ix = round_to_int(Pos.x);
			int iy = round_to_int(Pos.y);

			int Index = GetPureMapIndex(Pos);
			if(pTeleNr)
				*pTeleNr = IsTeleportHook(Index);
			if(pTeleNr && *pTeleNr)
			{
				if(pOutCollision)
					*pOutCollision = Pos;
				if(pOutBeforeCollision)
					*pOutBeforeCollision = Last;
				return TILE_TELEINHOOK;
			}

			int Hit = 0;
			if(CheckPoint(ix, iy))
			{
				if(!IsThrough(ix, iy, dx, dy, Pos0, Pos1))
					Hit = GetCollisionAt(ix, iy);
			}
			else if(IsHookBlocker(ix, iy, Pos0, Pos1))
			{
				Hit = TILE_NOHOOK;
			}
			if(Hit)
			{
				if(pOutCollision)
					*pOutCollision = Pos;
				if(pOutBeforeCollision)
					*pOutBeforeCollision = Last;
				return Hit;
			}
			Last = Pos;
		}
		if(pOutCollision)
			*pOutCollision = Pos1;
		if(pOutBeforeCollision)
			*pOutBeforeCollision = Pos1;
		return 0;
	}

	bool TestBox(vec2 Pos, vec2 Size) const
	{
		Size *= 0.5f;
		if(CheckPoint(Pos.x - Size.x, Pos.y - Size.y))
			return true;
		if(CheckPoint(Pos.x + Size.x, Pos.y - Size.y))
			return true;
		if(CheckPoint(Pos.x - Size.x, Pos.y + Size.y))
			return true;
		if(CheckPoint(Pos.x + Size.x, Pos.y + Size.y))
			return true;
		return false;
	}
	bool IsOnGround(vec2 Pos, float Size) const
	{
		if(CheckPoint(Pos.x + Size / 2, Pos.y + Size / 2 + 5))
			return true;
		if(CheckPoint(Pos.x - Size / 2, Pos.y + Size / 2 + 5))
			return true;
		return false;
	}
	void MoveBox(vec2 *pInoutPos, vec2 *pInoutVel, vec2 Size, vec2 Elasticity, bool *pGrounded) const
	{
		vec2 Pos = *pInoutPos;
		vec2 Vel = *pInoutVel;
		float Distance = length(Vel);
		int Max = round_truncate(Distance);
		if(Distance > 0.00001f)
		{
			float Fraction = 1.0f / (float)(Max + 1);
			float ElasticityX = std::clamp(Elasticity.x, -1.0f, 1.0f);
			float ElasticityY = std::clamp(Elasticity.y, -1.0f, 1.0f);
			for(int i = 0; i <= Max; i++)
			{
				if(Vel == vec2(0, 0))
					break;
				vec2 NewPos = Pos + Vel * Fraction;
				if(NewPos == Pos)
					break;
				if(TestBox(vec2(NewPos.x, NewPos.y), Size))
				{
					int Hits = 0;
					if(TestBox(vec2(Pos.x, NewPos.y), Size))
					{
						if(pGrounded && ElasticityY > 0 && Vel.y > 0)
							*pGrounded = true;
						NewPos.y = Pos.y;
						Vel.y *= -ElasticityY;
						Hits++;
					}
					if(TestBox(vec2(NewPos.x, Pos.y), Size))
					{
						NewPos.x = Pos.x;
						Vel.x *= -ElasticityX;
						Hits++;
					}
					if(Hits == 0)
					{
						if(pGrounded && ElasticityY > 0 && Vel.y > 0)
							*pGrounded = true;
						NewPos.y = Pos.y;
						Vel.y *= -ElasticityY;
						NewPos.x = Pos.x;
						Vel.x *= -ElasticityX;
					}
				}
				Pos = NewPos;
			}
		}
		*pInoutPos = Pos;
		*pInoutVel = Vel;
	}
};

// ---------------------------------------------------------------- character core + DDRace character
struct SInput
{
	int m_Direction = 0, m_TargetX = 0, m_TargetY = -1, m_Jump = 0, m_Hook = 0;
};

static constexpr float PhysicalSize() { return 28.0f; }
static constexpr vec2 PhysicalSizeVec2() { return vec2(28.0f, 28.0f); }
static constexpr float ProximityRadius = 28.0f; // CCharacterCore::PhysicalSize() used as entity radius
static constexpr int FREEZE_DELAY = 3; // sv_freeze_delay default

struct CTee
{
	// ----- CCharacterCore
	vec2 m_Pos, m_Vel, m_HookPos, m_HookDir, m_HookTeleBase;
	int m_HookTick = 0, m_HookState = HOOK_IDLE;
	bool m_NewHook = false;
	int m_Jumped = 0, m_JumpedTotal = 0, m_Jumps = 2;
	int m_Direction = 0;
	SInput m_CoreInput;
	int m_TriggeredEvents = 0;
	bool m_Reset = false;
	int m_Colliding = 0;
	bool m_LeftWall = false;
	bool m_EndlessHook = false, m_EndlessJump = false;
	int m_FreezeStart = 0;
	bool m_IsInFreeze = false, m_DeepFrozen = false, m_LiveFrozen = false;
	int m_CoreMoveRestrictions = 0;
	CTuningParams m_Tuning;

	// ----- CCharacter (server side)
	vec2 m_CharPos, m_PrevPos;
	SInput m_Input, m_SavedInput;
	int m_FreezeTime = 0;
	int m_MoveRestrictions = 0;
	bool m_LastRefillJumps = false;
	int m_TeleCheckpoint = 0;
	bool m_Alive = true;

	// ----- bookkeeping for RL
	int m_Tick = 0;          // server tick
	int m_StartTick = -1;    // tick when start line was crossed
	int m_FinishTick = -1;   // tick when finish line was crossed
	bool m_Started = false, m_Finished = false;
	int m_FreezeCount = 0;   // number of times frozen this episode
	int m_Teleported = 0;    // teleported during last step
	uint32_t m_Rng = 1;
	int m_ForceRandom = -1; // yalnızca demo doğrulama: çok çıkışlı ışınlayıcıda seçilecek çıkış

	int RandomOr0(int BelowThis)
	{
		if(BelowThis <= 1)
			return 0;
		if(m_ForceRandom >= 0)
			return std::min(m_ForceRandom, BelowThis - 1);
		m_Rng = m_Rng * 1664525u + 1013904223u;
		return (int)((m_Rng >> 8) % (uint32_t)BelowThis);
	}
};

struct CSim
{
	CCollision *m_pCol;
	std::vector<int> m_vIndices;

	void Spawn(CTee &t, vec2 Pos, uint32_t Seed)
	{
		t = CTee();
		t.m_Rng = Seed ? Seed : 1;
		t.m_Tick = 100;
		t.m_Pos = Pos;
		t.m_CharPos = Pos;
		t.m_PrevPos = Pos;
		t.m_HookPos = Pos;
	}

	// ---- CCharacterCore::Tick(UseInput, DoDeferredTick=true) for a lone tee
	void CoreTick(CTee &c, bool UseInput = true)
	{
		CCollision *m_pCollision = m_pCol;
		c.m_CoreMoveRestrictions = m_pCollision->GetMoveRestrictions(c.m_Pos);
		c.m_TriggeredEvents = 0;

		const bool Grounded = m_pCollision->IsOnGround(c.m_Pos, PhysicalSize());
		vec2 TargetDirection = normalize(vec2(c.m_CoreInput.m_TargetX, c.m_CoreInput.m_TargetY));

		c.m_Vel.y += c.m_Tuning.m_Gravity;

		float MaxSpeed = Grounded ? c.m_Tuning.m_GroundControlSpeed : c.m_Tuning.m_AirControlSpeed;
		float Accel = Grounded ? c.m_Tuning.m_GroundControlAccel : c.m_Tuning.m_AirControlAccel;
		float Friction = Grounded ? c.m_Tuning.m_GroundFriction : c.m_Tuning.m_AirFriction;

		if(UseInput)
		{
			c.m_Direction = c.m_CoreInput.m_Direction;

			if(c.m_CoreInput.m_Jump)
			{
				if(!(c.m_Jumped & 1))
				{
					if(Grounded && (!(c.m_Jumped & 2) || c.m_Jumps != 0))
					{
						c.m_TriggeredEvents |= COREEVENT_GROUND_JUMP;
						c.m_Vel.y = -c.m_Tuning.m_GroundJumpImpulse;
						if(c.m_Jumps > 1)
							c.m_Jumped |= 1;
						else
							c.m_Jumped |= 3;
						c.m_JumpedTotal = 0;
					}
					else if(!(c.m_Jumped & 2))
					{
						c.m_TriggeredEvents |= COREEVENT_AIR_JUMP;
						c.m_Vel.y = -c.m_Tuning.m_AirJumpImpulse;
						c.m_Jumped |= 3;
						c.m_JumpedTotal++;
					}
				}
			}
			else
			{
				c.m_Jumped &= ~1;
			}

			if(c.m_CoreInput.m_Hook)
			{
				if(c.m_HookState == HOOK_IDLE)
				{
					c.m_HookState = HOOK_FLYING;
					c.m_HookPos = c.m_Pos + TargetDirection * PhysicalSize() * 1.5f;
					c.m_HookDir = TargetDirection;
					c.m_HookTick = (float)SERVER_TICK_SPEED * (1.25f - c.m_Tuning.m_HookDuration);
					c.m_TriggeredEvents |= COREEVENT_HOOK_LAUNCH;
				}
			}
			else
			{
				c.m_HookState = HOOK_IDLE;
				c.m_HookPos = c.m_Pos;
			}
		}

		if(Grounded)
		{
			c.m_Jumped &= ~2;
			c.m_JumpedTotal = 0;
		}

		if(c.m_Direction < 0)
			c.m_Vel.x = SaturatedAdd(-MaxSpeed, MaxSpeed, c.m_Vel.x, -Accel);
		if(c.m_Direction > 0)
			c.m_Vel.x = SaturatedAdd(-MaxSpeed, MaxSpeed, c.m_Vel.x, Accel);
		if(c.m_Direction == 0)
			c.m_Vel.x *= Friction;

		if(c.m_HookState == HOOK_IDLE)
		{
			c.m_HookPos = c.m_Pos;
		}
		else if(c.m_HookState >= HOOK_RETRACT_START && c.m_HookState < HOOK_RETRACT_END)
		{
			c.m_HookState++;
		}
		else if(c.m_HookState == HOOK_RETRACT_END)
		{
			c.m_TriggeredEvents |= COREEVENT_HOOK_RETRACT;
			c.m_HookState = HOOK_RETRACTED;
		}
		else if(c.m_HookState == HOOK_FLYING)
		{
			vec2 HookBase = c.m_Pos;
			if(c.m_NewHook)
				HookBase = c.m_HookTeleBase;
			vec2 NewPos = c.m_HookPos + c.m_HookDir * c.m_Tuning.m_HookFireSpeed;
			if(distance(HookBase, NewPos) > c.m_Tuning.m_HookLength)
			{
				c.m_HookState = HOOK_RETRACT_START;
				NewPos = HookBase + normalize(NewPos - HookBase) * c.m_Tuning.m_HookLength;
				c.m_Reset = true;
			}

			bool GoingToHitGround = false;
			bool GoingToRetract = false;
			bool GoingThroughTele = false;
			int TeleNr = 0;
			int Hit = m_pCollision->IntersectLineTeleHook(c.m_HookPos, NewPos, &NewPos, nullptr, &TeleNr);
			if(Hit)
			{
				if(Hit == TILE_NOHOOK)
					GoingToRetract = true;
				else if(Hit == TILE_TELEINHOOK)
					GoingThroughTele = true;
				else
					GoingToHitGround = true;
				c.m_Reset = true;
			}

			// (no other players to hook)

			if(c.m_HookState == HOOK_FLYING)
			{
				if(GoingToHitGround)
				{
					c.m_TriggeredEvents |= COREEVENT_HOOK_ATTACH_GROUND;
					c.m_HookState = HOOK_GRABBED;
				}
				else if(GoingToRetract)
				{
					c.m_TriggeredEvents |= COREEVENT_HOOK_HIT_NOHOOK;
					c.m_HookState = HOOK_RETRACT_START;
				}

				if(GoingThroughTele && !m_pCollision->TeleOuts(TeleNr - 1).empty())
				{
					c.m_TriggeredEvents = 0;
					c.m_NewHook = true;
					int RandomOut = c.RandomOr0(m_pCollision->TeleOuts(TeleNr - 1).size());
					c.m_HookPos = m_pCollision->TeleOuts(TeleNr - 1)[RandomOut] + TargetDirection * PhysicalSize() * 1.5f;
					c.m_HookDir = TargetDirection;
					c.m_HookTeleBase = c.m_HookPos;
				}
				else
				{
					c.m_HookPos = NewPos;
				}
			}
		}

		if(c.m_HookState == HOOK_GRABBED)
		{
			if(distance(c.m_HookPos, c.m_Pos) > 46.0f)
			{
				vec2 HookVel = normalize(c.m_HookPos - c.m_Pos) * c.m_Tuning.m_HookDragAccel;
				if(HookVel.y > 0)
					HookVel.y *= 0.3f;
				if((HookVel.x < 0 && c.m_Direction < 0) || (HookVel.x > 0 && c.m_Direction > 0))
					HookVel.x *= 0.95f;
				else
					HookVel.x *= 0.75f;
				vec2 NewVel = c.m_Vel + HookVel;
				const float NewVelLength = length(NewVel);
				if(NewVelLength < c.m_Tuning.m_HookDragSpeed || NewVelLength < length(c.m_Vel))
					c.m_Vel = NewVel;
			}
			c.m_HookTick++;
		}

		// TickDeferred (world present, no other characters)
		if(c.m_HookState != HOOK_FLYING)
			c.m_NewHook = false;
		if(length(c.m_Vel) > 6000)
			c.m_Vel = normalize(c.m_Vel) * 6000;
	}

	// ---- CCharacterCore::Move
	void CoreMove(CTee &c)
	{
		float RampValue = VelocityRamp(length(c.m_Vel) * 50, c.m_Tuning.m_VelrampStart, c.m_Tuning.m_VelrampRange, c.m_Tuning.m_VelrampCurvature);
		c.m_Vel.x = c.m_Vel.x * RampValue;
		vec2 NewPos = c.m_Pos;
		vec2 OldVel = c.m_Vel;
		bool Grounded = false;
		m_pCol->MoveBox(&NewPos, &c.m_Vel, PhysicalSizeVec2(), vec2(c.m_Tuning.m_GroundElasticityX, c.m_Tuning.m_GroundElasticityY), &Grounded);
		if(Grounded)
		{
			c.m_Jumped &= ~2;
			c.m_JumpedTotal = 0;
		}
		c.m_Colliding = 0;
		if(c.m_Vel.x < 0.001f && c.m_Vel.x > -0.001f)
		{
			if(OldVel.x > 0)
				c.m_Colliding = 1;
			else if(OldVel.x < 0)
				c.m_Colliding = 2;
		}
		else
			c.m_LeftWall = true;
		c.m_Vel.x = c.m_Vel.x * (1.0f / RampValue);
		// player collision: no colliders
		c.m_Pos = NewPos;
	}

	// ---- CCharacterCore::Quantize (Write + Read through the net object)
	static void Quantize(CTee &c)
	{
		c.m_Pos.x = round_to_int(c.m_Pos.x);
		c.m_Pos.y = round_to_int(c.m_Pos.y);
		c.m_Vel.x = round_to_int(c.m_Vel.x * 256.0f) / 256.0f;
		c.m_Vel.y = round_to_int(c.m_Vel.y * 256.0f) / 256.0f;
		c.m_HookPos.x = round_to_int(c.m_HookPos.x);
		c.m_HookPos.y = round_to_int(c.m_HookPos.y);
		c.m_HookDir.x = round_to_int(c.m_HookDir.x * 256.0f) / 256.0f;
		c.m_HookDir.y = round_to_int(c.m_HookDir.y * 256.0f) / 256.0f;
	}

	bool Freeze(CTee &t, int Seconds)
	{
		if(Seconds <= 0 || t.m_FreezeTime > Seconds * SERVER_TICK_SPEED)
			return false;
		if(t.m_FreezeTime == 0 || t.m_FreezeStart < t.m_Tick - SERVER_TICK_SPEED)
		{
			if(t.m_FreezeTime == 0)
				t.m_FreezeCount++;
			t.m_FreezeTime = Seconds * SERVER_TICK_SPEED;
			t.m_FreezeStart = t.m_Tick;
			return true;
		}
		return false;
	}
	bool Freeze(CTee &t) { return Freeze(t, FREEZE_DELAY); }
	static bool Unfreeze(CTee &t)
	{
		if(t.m_FreezeTime > 0)
		{
			t.m_FreezeTime = 0;
			t.m_FreezeStart = 0;
			return true;
		}
		return false;
	}
	static void ResetHook(CTee &t)
	{
		t.m_HookState = HOOK_RETRACTED;
		t.m_TriggeredEvents |= COREEVENT_HOOK_RETRACT;
		t.m_HookPos = t.m_Pos;
	}

	bool TouchesDeath(const CTee &t) const
	{
		const CCollision *C = m_pCol;
		const float r = ProximityRadius / 3.f;
		const vec2 &P = t.m_CharPos;
		return C->GetCollisionAt(P.x + r, P.y - r) == TILE_DEATH ||
		       C->GetCollisionAt(P.x + r, P.y + r) == TILE_DEATH ||
		       C->GetCollisionAt(P.x - r, P.y - r) == TILE_DEATH ||
		       C->GetCollisionAt(P.x - r, P.y + r) == TILE_DEATH ||
		       C->GetFrontCollisionAt(P.x + r, P.y - r) == TILE_DEATH ||
		       C->GetFrontCollisionAt(P.x + r, P.y + r) == TILE_DEATH ||
		       C->GetFrontCollisionAt(P.x - r, P.y - r) == TILE_DEATH ||
		       C->GetFrontCollisionAt(P.x - r, P.y + r) == TILE_DEATH;
	}

	void DDRaceTick(CTee &t)
	{
		t.m_Input = t.m_SavedInput;
		if(t.m_LiveFrozen)
		{
			t.m_Input.m_Direction = 0;
			t.m_Input.m_Jump = 0;
		}
		if(t.m_FreezeTime > 0)
		{
			t.m_FreezeTime--;
			t.m_Input.m_Direction = 0;
			t.m_Input.m_Jump = 0;
			t.m_Input.m_Hook = 0;
			if(t.m_FreezeTime == 1)
				Unfreeze(t);
		}
		int Index = m_pCol->GetPureMapIndex(t.m_CharPos);
		const int aTiles[] = {m_pCol->GetTileIndex(Index), m_pCol->GetFrontTileIndex(Index)};
		t.m_IsInFreeze = false;
		for(const int Tile : aTiles)
		{
			if(Tile == TILE_FREEZE || Tile == TILE_DFREEZE || Tile == TILE_LFREEZE || Tile == TILE_DEATH)
			{
				t.m_IsInFreeze = true;
				break;
			}
		}
		t.m_IsInFreeze |= TouchesDeath(t);
	}

	void HandleSkippableTiles(CTee &t, int Index)
	{
		if(TouchesDeath(t))
		{
			t.m_Alive = false;
			return;
		}
		const vec2 &P = t.m_CharPos;
		if(round_to_int(P.x) / 32 < -200 || round_to_int(P.x) / 32 > m_pCol->GetWidth() + 200 ||
			round_to_int(P.y) / 32 < -200 || round_to_int(P.y) / 32 > m_pCol->GetHeight() + 200)
		{
			t.m_Alive = false;
			return;
		}
		if(Index < 0)
			return;

		if(m_pCol->IsSpeedup(Index))
		{
			vec2 Direction, TempVel = t.m_Vel;
			int Force, Type, MaxSpeed = 0;
			m_pCol->GetSpeedup(Index, &Direction, &Force, &MaxSpeed, &Type);

			if(Type == TILE_SPEED_BOOST_OLD)
			{
				float TeeAngle, SpeederAngle, DiffAngle, SpeedLeft, TeeSpeed;
				if(Force == 255 && MaxSpeed)
				{
					t.m_Vel = Direction * (MaxSpeed / 5);
				}
				else
				{
					if(MaxSpeed > 0 && MaxSpeed < 5)
						MaxSpeed = 5;
					if(MaxSpeed > 0)
					{
						if(Direction.x > 0.0000001f)
							SpeederAngle = -std::atan(Direction.y / Direction.x);
						else if(Direction.x < 0.0000001f)
							SpeederAngle = std::atan(Direction.y / Direction.x) + 2.0f * std::asin(1.0f);
						else if(Direction.y > 0.0000001f)
							SpeederAngle = std::asin(1.0f);
						else
							SpeederAngle = std::asin(-1.0f);

						if(SpeederAngle < 0)
							SpeederAngle = 4.0f * std::asin(1.0f) + SpeederAngle;

						if(TempVel.x > 0.0000001f)
							TeeAngle = -std::atan(TempVel.y / TempVel.x);
						else if(TempVel.x < 0.0000001f)
							TeeAngle = std::atan(TempVel.y / TempVel.x) + 2.0f * std::asin(1.0f);
						else if(TempVel.y > 0.0000001f)
							TeeAngle = std::asin(1.0f);
						else
							TeeAngle = std::asin(-1.0f);

						if(TeeAngle < 0)
							TeeAngle = 4.0f * std::asin(1.0f) + TeeAngle;

						TeeSpeed = std::sqrt(std::pow(TempVel.x, 2) + std::pow(TempVel.y, 2));

						DiffAngle = SpeederAngle - TeeAngle;
						SpeedLeft = MaxSpeed / 5.0f - std::cos(DiffAngle) * TeeSpeed;
						const int SpeedLeftInt = round_truncate(SpeedLeft);
						const bool Exceeds = SpeedLeftInt != std::numeric_limits<int>::min() && absolute(SpeedLeftInt) > Force;
						if(Exceeds && SpeedLeft > 0.0000001f)
							TempVel += Direction * Force;
						else if(Exceeds)
							TempVel += Direction * -Force;
						else
							TempVel += Direction * SpeedLeft;
					}
					else
						TempVel += Direction * Force;

					t.m_Vel = ClampVel(t.m_MoveRestrictions, TempVel);
				}
			}
			else if(Type == TILE_SPEED_BOOST)
			{
				constexpr float MaxSpeedScale = 5.0f;
				if(MaxSpeed == 0)
				{
					float MaxRampSpeed = t.m_Tuning.m_VelrampRange / (50 * ::log(std::max((float)t.m_Tuning.m_VelrampCurvature, 1.01f)));
					MaxSpeed = std::max(MaxRampSpeed, t.m_Tuning.m_VelrampStart / 50) * MaxSpeedScale;
				}
				float CurrentDirectionalSpeed = dot(Direction, t.m_Vel);
				float TempMaxSpeed = MaxSpeed / MaxSpeedScale;
				if(CurrentDirectionalSpeed + Force > TempMaxSpeed)
					TempVel += Direction * (TempMaxSpeed - CurrentDirectionalSpeed);
				else
					TempVel += Direction * Force;
				t.m_Vel = ClampVel(t.m_MoveRestrictions, TempVel);
			}
		}
	}

	void HandleTiles(CTee &t, int Index)
	{
		int MapIndex = Index;
		int TileIndex = m_pCol->GetTileIndex(MapIndex);
		int TileFIndex = m_pCol->GetFrontTileIndex(MapIndex);
		t.m_MoveRestrictions = m_pCol->GetMoveRestrictions(t.m_CharPos, 18.0f, MapIndex);
		if(Index < 0)
		{
			t.m_LastRefillJumps = false;
			return;
		}
		int TeleCheckpoint = m_pCol->IsTeleCheckpoint(MapIndex);
		if(TeleCheckpoint)
			t.m_TeleCheckpoint = TeleCheckpoint;

		// race start / finish (DDRace controller)
		if(TileIndex == TILE_START || TileFIndex == TILE_START)
		{
			if(!t.m_Finished)
			{
				t.m_Started = true;
				t.m_StartTick = t.m_Tick;
			}
		}
		if((TileIndex == TILE_FINISH || TileFIndex == TILE_FINISH) && t.m_Started && !t.m_Finished)
		{
			t.m_Finished = true;
			t.m_FinishTick = t.m_Tick;
		}

		// freeze
		if(((TileIndex == TILE_FREEZE) || (TileFIndex == TILE_FREEZE)) && !t.m_DeepFrozen)
			Freeze(t);
		else if(((TileIndex == TILE_UNFREEZE) || (TileFIndex == TILE_UNFREEZE)) && !t.m_DeepFrozen)
			Unfreeze(t);

		// deep freeze
		if(((TileIndex == TILE_DFREEZE) || (TileFIndex == TILE_DFREEZE)) && !t.m_DeepFrozen)
			t.m_DeepFrozen = true;
		else if(((TileIndex == TILE_DUNFREEZE) || (TileFIndex == TILE_DUNFREEZE)) && t.m_DeepFrozen)
			t.m_DeepFrozen = false;

		// live freeze
		if((TileIndex == TILE_LFREEZE) || (TileFIndex == TILE_LFREEZE))
			t.m_LiveFrozen = true;
		else if((TileIndex == TILE_LUNFREEZE) || (TileFIndex == TILE_LUNFREEZE))
			t.m_LiveFrozen = false;

		// endless hook
		if((TileIndex == TILE_EHOOK_ENABLE) || (TileFIndex == TILE_EHOOK_ENABLE))
			t.m_EndlessHook = true;
		else if((TileIndex == TILE_EHOOK_DISABLE) || (TileFIndex == TILE_EHOOK_DISABLE))
			t.m_EndlessHook = false;

		// unlimited air jumps
		if(((TileIndex == TILE_UNLIMITED_JUMPS_ENABLE) || (TileFIndex == TILE_UNLIMITED_JUMPS_ENABLE)) && !t.m_EndlessJump)
			t.m_EndlessJump = true;
		else if(((TileIndex == TILE_UNLIMITED_JUMPS_DISABLE) || (TileFIndex == TILE_UNLIMITED_JUMPS_DISABLE)) && t.m_EndlessJump)
			t.m_EndlessJump = false;

		// walljump
		if((TileIndex == TILE_WALLJUMP) || (TileFIndex == TILE_WALLJUMP))
		{
			if(t.m_Vel.y > 0 && t.m_Colliding && t.m_LeftWall)
			{
				t.m_LeftWall = false;
				t.m_JumpedTotal = t.m_Jumps >= 2 ? t.m_Jumps - 2 : 0;
				t.m_Jumped = 1;
			}
		}

		// refill jumps
		if(((TileIndex == TILE_REFILL_JUMPS) || (TileFIndex == TILE_REFILL_JUMPS)) && !t.m_LastRefillJumps)
		{
			t.m_JumpedTotal = 0;
			t.m_Jumped = 0;
			t.m_LastRefillJumps = true;
		}
		if((TileIndex != TILE_REFILL_JUMPS) && (TileFIndex != TILE_REFILL_JUMPS))
			t.m_LastRefillJumps = false;

		// stopper
		if(t.m_Vel.y > 0 && (t.m_MoveRestrictions & CANTMOVE_DOWN))
		{
			t.m_Jumped = 0;
			t.m_JumpedTotal = 0;
		}
		t.m_Vel = ClampVel(t.m_MoveRestrictions, t.m_Vel);

		// teleporters
		int z = m_pCol->IsTeleport(MapIndex);
		if(z && !m_pCol->TeleOuts(z - 1).empty())
		{
			int TeleOut = t.RandomOr0(m_pCol->TeleOuts(z - 1).size());
			t.m_Pos = m_pCol->TeleOuts(z - 1)[TeleOut];
			ResetHook(t);
			t.m_Teleported = 1;
			return;
		}
		const int EvilTeleport = m_pCol->IsEvilTeleport(MapIndex);
		if(EvilTeleport && !m_pCol->TeleOuts(EvilTeleport - 1).empty())
		{
			int TeleOut = t.RandomOr0(m_pCol->TeleOuts(EvilTeleport - 1).size());
			t.m_Pos = m_pCol->TeleOuts(EvilTeleport - 1)[TeleOut];
			t.m_Vel = vec2(0, 0);
			ResetHook(t);
			t.m_Teleported = 2;
			return;
		}
		const bool CheckEvil = m_pCol->IsCheckEvilTeleport(MapIndex);
		if(CheckEvil || m_pCol->IsCheckTeleport(MapIndex))
		{
			for(int k = t.m_TeleCheckpoint - 1; k >= 0; k--)
			{
				if(!m_pCol->TeleCheckOuts(k).empty())
				{
					int TeleOut = t.RandomOr0(m_pCol->TeleCheckOuts(k).size());
					t.m_Pos = m_pCol->TeleCheckOuts(k)[TeleOut];
					if(CheckEvil)
						t.m_Vel = vec2(0, 0);
					ResetHook(t);
					t.m_Teleported = CheckEvil ? 2 : 1;
					return;
				}
			}
			t.m_Pos = m_pCol->m_Spawn;
			if(CheckEvil)
				t.m_Vel = vec2(0, 0);
			ResetHook(t);
			t.m_Teleported = CheckEvil ? 2 : 1;
			return;
		}
	}

	void DDRacePostCoreTick(CTee &t)
	{
		if(t.m_EndlessHook)
			t.m_HookTick = 0;
		if(t.m_DeepFrozen)
			Freeze(t);

		if(t.m_Jumps == -1)
			t.m_Jumped |= 2;
		else if(t.m_Jumps == 0)
			t.m_Jumped |= 2;
		else if(t.m_Jumps == 1 && t.m_Jumped > 0)
			t.m_Jumped |= 2;
		else if(t.m_JumpedTotal < t.m_Jumps - 1 && t.m_Jumped > 1)
			t.m_Jumped = 1;

		if(t.m_EndlessJump && t.m_Jumped > 1)
			t.m_Jumped = 1;

		int CurrentIndex = m_pCol->GetMapIndex(t.m_CharPos);
		HandleSkippableTiles(t, CurrentIndex);
		if(!t.m_Alive)
			return;

		m_pCol->GetMapIndices(t.m_PrevPos, t.m_CharPos, m_vIndices);
		if(!m_vIndices.empty())
		{
			for(int Index : m_vIndices)
			{
				// DDNet keeps handling the remaining swept tiles even after a teleport
				HandleTiles(t, Index);
				if(!t.m_Alive)
					return;
			}
		}
		else
		{
			HandleTiles(t, CurrentIndex);
		}
	}

	// One full server tick for one tee (CGameWorld::Tick with one character).
	void Tick(CTee &t, const SInput &In)
	{
		if(!t.m_Alive)
			return;
		t.m_Tick++;
		t.m_Teleported = 0;

		// OnPredictedInput
		t.m_SavedInput = In;
		if(t.m_SavedInput.m_TargetX == 0 && t.m_SavedInput.m_TargetY == 0)
			t.m_SavedInput.m_TargetY = -1;

		// CCharacter::Tick -> PreTick
		DDRaceTick(t);
		t.m_CoreInput = t.m_Input;
		CoreTick(t);
		// HandleWeapons: not simulated (solo gores does not need weapons)
		DDRacePostCoreTick(t);
		t.m_PrevPos = t.m_Pos;

		// CCharacter::TickDeferred
		CoreMove(t);
		Quantize(t);
		t.m_CharPos = t.m_Pos;
	}
};

// ---------------------------------------------------------------- observation categories
enum
{
	CAT_AIR = 0, CAT_SOLID, CAT_NOHOOK, CAT_FREEZE, CAT_DEATH, CAT_UNFREEZE, CAT_FINISH, CAT_START,
	CAT_STOPPER, CAT_TELE, CAT_SPEEDUP, CAT_SPECIAL, NUM_CATS
};

static int CategoryOf(const CCollision &C, int i)
{
	int g = C.m_Tiles[i].m_Index;
	int f = C.m_HasFront ? C.m_Front[i].m_Index : 0;
	auto any = [&](int v) { return g == v || f == v; };
	if(any(TILE_DEATH))
		return CAT_DEATH;
	if(any(TILE_FREEZE) || any(TILE_DFREEZE) || any(TILE_LFREEZE))
		return CAT_FREEZE;
	if(g == TILE_SOLID)
		return CAT_SOLID;
	if(g == TILE_NOHOOK)
		return CAT_NOHOOK;
	if(any(TILE_FINISH))
		return CAT_FINISH;
	if(any(TILE_START))
		return CAT_START;
	if(any(TILE_UNFREEZE) || any(TILE_DUNFREEZE) || any(TILE_LUNFREEZE))
		return CAT_UNFREEZE;
	if(any(TILE_STOP) || any(TILE_STOPS) || any(TILE_STOPA))
		return CAT_STOPPER;
	if(C.m_HasTele)
	{
		int tt = C.m_Tele[i].m_Type;
		if(tt == TILE_TELEIN || tt == TILE_TELEINEVIL || tt == TILE_TELECHECKIN || tt == TILE_TELECHECKINEVIL || tt == TILE_TELEINHOOK)
			return CAT_TELE;
	}
	if(C.m_HasSpeedup && C.m_Speedup[i].m_Force > 0)
		return CAT_SPEEDUP;
	if(any(TILE_WALLJUMP) || any(TILE_REFILL_JUMPS) || any(TILE_EHOOK_ENABLE) || any(TILE_EHOOK_DISABLE) ||
		any(TILE_THROUGH) || any(TILE_THROUGH_ALL) || any(TILE_THROUGH_DIR) || any(TILE_THROUGH_CUT) ||
		any(TILE_UNLIMITED_JUMPS_ENABLE) || any(TILE_UNLIMITED_JUMPS_DISABLE))
		return CAT_SPECIAL;
	return CAT_AIR;
}

struct CMapHandle
{
	CCollision m_Col;
	std::vector<uint8_t> m_Cats;
};

struct CBatch
{
	CMapHandle *m_pMap;
	CSim m_Sim;
	std::vector<CTee> m_Tees;
	std::vector<CMapHandle *> m_Maps; // tee başına harita (varsayılan m_pMap)
	uint32_t m_Seed;
};

// ---------------------------------------------------------------- C API
enum
{
	STATE_POS_X = 0, STATE_POS_Y, STATE_VEL_X, STATE_VEL_Y, STATE_HOOK_STATE, STATE_HOOK_X, STATE_HOOK_Y,
	STATE_HOOK_TICK, STATE_JUMPED, STATE_JUMPED_TOTAL, STATE_JUMPS, STATE_GROUNDED, STATE_FREEZE_TIME,
	STATE_DEEP_FROZEN, STATE_LIVE_FROZEN, STATE_ENDLESS_HOOK, STATE_ENDLESS_JUMP, STATE_STARTED,
	STATE_FINISHED, STATE_ALIVE, STATE_COLLIDING, STATE_TICK, STATE_FREEZE_COUNT, STATE_TELEPORTED,
	STATE_START_TICK, STATE_FINISH_TICK, STATE_DIM
};

API int ts_version() { return 1; }
API int ts_state_dim() { return STATE_DIM; }
API int ts_num_categories() { return NUM_CATS; }

// game/front: w*h*2 bytes (index, flags). tele: w*h*2 (number, type). speedup: w*h*4 int16 (force, maxspeed, type, angle).
API void *ts_map_new(int w, int h, const uint8_t *game, const uint8_t *front, const uint8_t *tele, const int16_t *speedup, float spawn_x, float spawn_y)
{
	auto *M = new CMapHandle();
	CCollision &C = M->m_Col;
	C.m_Width = w;
	C.m_Height = h;
	const int N = w * h;
	C.m_Tiles.resize(N);
	for(int i = 0; i < N; i++)
		C.m_Tiles[i] = {game[i * 2], game[i * 2 + 1]};
	if(front)
	{
		C.m_HasFront = true;
		C.m_Front.resize(N);
		for(int i = 0; i < N; i++)
			C.m_Front[i] = {front[i * 2], front[i * 2 + 1]};
	}
	if(tele)
	{
		C.m_HasTele = true;
		C.m_Tele.resize(N);
		for(int i = 0; i < N; i++)
			C.m_Tele[i] = {tele[i * 2], tele[i * 2 + 1]};
	}
	if(speedup)
	{
		C.m_HasSpeedup = true;
		C.m_Speedup.resize(N);
		for(int i = 0; i < N; i++)
			C.m_Speedup[i] = {(uint8_t)speedup[i * 4], (uint8_t)speedup[i * 4 + 1], (uint8_t)speedup[i * 4 + 2], speedup[i * 4 + 3]};
	}
	C.m_Spawn = vec2(spawn_x, spawn_y);
	C.InitTele();
	M->m_Cats.resize(N);
	for(int i = 0; i < N; i++)
		M->m_Cats[i] = (uint8_t)CategoryOf(C, i);
	return M;
}

API void ts_map_free(void *m) { delete (CMapHandle *)m; }

API void ts_map_categories(void *m, uint8_t *out)
{
	auto *M = (CMapHandle *)m;
	std::memcpy(out, M->m_Cats.data(), M->m_Cats.size());
}

API void *ts_batch_new(void *m, int n, uint32_t seed)
{
	auto *B = new CBatch();
	B->m_pMap = (CMapHandle *)m;
	B->m_Sim.m_pCol = &B->m_pMap->m_Col;
	B->m_Tees.resize(n);
	B->m_Maps.assign(n, B->m_pMap);
	B->m_Seed = seed;
	for(int i = 0; i < n; i++)
		B->m_Sim.Spawn(B->m_Tees[i], B->m_pMap->m_Col.m_Spawn, seed * 2654435761u + i + 1);
	return B;
}

API void ts_batch_free(void *b) { delete (CBatch *)b; }

// i. tee'nin haritasını değiştirir; ardından ts_reset gerekir.
API void ts_batch_set_map(void *b, int i, void *m)
{
	((CBatch *)b)->m_Maps[i] = (CMapHandle *)m;
}

// Bütün dst tee'lerini src'nin i. tee'sinin tam kopyası yapar (harita dahil). Arama / ölçüm için.
API void ts_batch_fill(void *dst, const void *src, int i)
{
	auto *D = (CBatch *)dst;
	const auto *S = (const CBatch *)src;
	std::fill(D->m_Tees.begin(), D->m_Tees.end(), S->m_Tees[i]);
	std::fill(D->m_Maps.begin(), D->m_Maps.end(), S->m_Maps[i]);
}

// hook_fire_speed (*100, KoG ~7925..8075). ts_reset sıfırlar; reset'ten sonra çağrılır.
API void ts_set_hook_fire_speed(void *b, const int32_t *mask, const int32_t *speed)
{
	auto *B = (CBatch *)b;
	for(size_t i = 0; i < B->m_Tees.size(); i++)
		if(!mask || mask[i])
			B->m_Tees[i].m_Tuning.m_HookFireSpeed.Set(speed[i]);
}

// Reset tees where mask[i] != 0 (mask may be NULL = all). pos: n*2 floats or NULL (= map spawn).
// started: if non-NULL, sets the "race started" flag (useful when spawning mid-map).
API void ts_reset(void *b, const int32_t *mask, const float *pos, const int32_t *started)
{
	auto *B = (CBatch *)b;
	for(size_t i = 0; i < B->m_Tees.size(); i++)
	{
		if(mask && !mask[i])
			continue;
		vec2 P = pos ? vec2(pos[i * 2], pos[i * 2 + 1]) : B->m_Maps[i]->m_Col.m_Spawn;
		B->m_Seed = B->m_Seed * 1664525u + 1013904223u;
		B->m_Sim.Spawn(B->m_Tees[i], P, B->m_Seed);
		if(started && started[i])
		{
			B->m_Tees[i].m_Started = true;
			B->m_Tees[i].m_StartTick = B->m_Tees[i].m_Tick;
		}
	}
}

// Reset sonrası hareket durumunu ayarlar (demodaki bir andan başlatmak için). mask NULL = hepsi.
// v: n*8 int32 (vel_x, vel_y [1/256], jumped, jumped_total, jumps, endless_hook, endless_jump, tele_checkpoint)
API void ts_set_motion(void *b, const int32_t *mask, const int32_t *v)
{
	auto *B = (CBatch *)b;
	for(size_t i = 0; i < B->m_Tees.size(); i++)
	{
		if(mask && !mask[i])
			continue;
		CTee &t = B->m_Tees[i];
		const int32_t *p = v + i * 8;
		t.m_Vel = vec2(p[0] / 256.0f, p[1] / 256.0f);
		t.m_Jumped = p[2];
		t.m_JumpedTotal = p[3];
		t.m_Jumps = p[4];
		t.m_EndlessHook = p[5] != 0;
		t.m_EndlessJump = p[6] != 0;
		t.m_TeleCheckpoint = p[7];
	}
}

// Dead reckoning (CGameClient::OnNewSnapshot -> Evolve): snapshot'taki eski karakter çekirdeğini
// girdisiz fizikle ileri sarar. core: n*15 int32, CNetObj_CharacterCore alan sırasıyla (yerinde güncellenir).
API void ts_evolve(void *m, int32_t *core, const int32_t *target_tick, int n)
{
	CSim Sim;
	Sim.m_pCol = &((CMapHandle *)m)->m_Col;
	for(int i = 0; i < n; i++)
	{
		int32_t *o = core + i * 15;
		if(o[0] >= target_tick[i])
			continue;
		CTee t;
		t.m_Pos = vec2(o[1], o[2]);
		t.m_Vel = vec2(o[3] / 256.0f, o[4] / 256.0f);
		t.m_Direction = o[6];
		t.m_Jumped = o[7];
		t.m_HookState = o[9];
		t.m_HookTick = o[10];
		t.m_HookPos = vec2(o[11], o[12]);
		t.m_HookDir = vec2(o[13] / 256.0f, o[14] / 256.0f);
		for(; o[0] < target_tick[i]; o[0]++)
		{
			Sim.CoreTick(t, false);
			Sim.CoreMove(t);
			CSim::Quantize(t);
		}
		o[1] = round_to_int(t.m_Pos.x);
		o[2] = round_to_int(t.m_Pos.y);
		o[3] = round_to_int(t.m_Vel.x * 256.0f);
		o[4] = round_to_int(t.m_Vel.y * 256.0f);
		o[7] = t.m_Jumped;
		o[9] = t.m_HookState;
		o[10] = t.m_HookTick;
		o[11] = round_to_int(t.m_HookPos.x);
		o[12] = round_to_int(t.m_HookPos.y);
		o[13] = round_to_int(t.m_HookDir.x * 256.0f);
		o[14] = round_to_int(t.m_HookDir.y * 256.0f);
	}
}

// inputs: n*5 int32 (direction, target_x, target_y, jump, hook). Runs `repeat` ticks with the same input
// (stops early for a tee that dies or finishes).
API void ts_step(void *b, const int32_t *inputs, int repeat)
{
	auto *B = (CBatch *)b;
	const int n = (int)B->m_Tees.size();
	for(int i = 0; i < n; i++)
	{
		SInput In;
		In.m_Direction = inputs[i * 5 + 0];
		In.m_TargetX = inputs[i * 5 + 1];
		In.m_TargetY = inputs[i * 5 + 2];
		In.m_Jump = inputs[i * 5 + 3];
		In.m_Hook = inputs[i * 5 + 4];
		CTee &t = B->m_Tees[i];
		B->m_Sim.m_pCol = &B->m_Maps[i]->m_Col;
		int Tele = 0;
		for(int r = 0; r < repeat; r++)
		{
			B->m_Sim.Tick(t, In);
			Tele |= t.m_Teleported;
			if(!t.m_Alive || t.m_Finished)
				break;
		}
		t.m_Teleported = Tele;
	}
}

// durum vektörü (STATE_* düzeni); veri seti çıkarma da bunu kullanır
static void FillState(const CCollision &C, const CTee &t, float *o)
{
	o[STATE_POS_X] = t.m_Pos.x;
	o[STATE_POS_Y] = t.m_Pos.y;
	o[STATE_VEL_X] = t.m_Vel.x;
	o[STATE_VEL_Y] = t.m_Vel.y;
	o[STATE_HOOK_STATE] = (float)t.m_HookState;
	o[STATE_HOOK_X] = t.m_HookPos.x;
	o[STATE_HOOK_Y] = t.m_HookPos.y;
	o[STATE_HOOK_TICK] = (float)t.m_HookTick;
	o[STATE_JUMPED] = (float)t.m_Jumped;
	o[STATE_JUMPED_TOTAL] = (float)t.m_JumpedTotal;
	o[STATE_JUMPS] = (float)t.m_Jumps;
	o[STATE_GROUNDED] = C.IsOnGround(t.m_Pos, PhysicalSize()) ? 1.f : 0.f;
	o[STATE_FREEZE_TIME] = (float)t.m_FreezeTime;
	o[STATE_DEEP_FROZEN] = t.m_DeepFrozen;
	o[STATE_LIVE_FROZEN] = t.m_LiveFrozen;
	o[STATE_ENDLESS_HOOK] = t.m_EndlessHook;
	o[STATE_ENDLESS_JUMP] = t.m_EndlessJump;
	o[STATE_STARTED] = t.m_Started;
	o[STATE_FINISHED] = t.m_Finished;
	o[STATE_ALIVE] = t.m_Alive;
	o[STATE_COLLIDING] = (float)t.m_Colliding;
	o[STATE_TICK] = (float)t.m_Tick;
	o[STATE_FREEZE_COUNT] = (float)t.m_FreezeCount;
	o[STATE_TELEPORTED] = (float)t.m_Teleported;
	o[STATE_START_TICK] = (float)t.m_StartTick;
	o[STATE_FINISH_TICK] = (float)t.m_FinishTick;
}

API void ts_get_state(void *b, float *out)
{
	auto *B = (CBatch *)b;
	for(size_t i = 0; i < B->m_Tees.size(); i++)
		FillState(B->m_Maps[i]->m_Col, B->m_Tees[i], out + i * STATE_DIM);
}

// Egocentric tile-category crop: out = n * oh * ow bytes, centered on the tee's tile.
// Cells outside the map repeat the border tile (DDNet clamps collision lookups the same way).
API void ts_get_obs(void *b, int oh, int ow, uint8_t *out)
{
	auto *B = (CBatch *)b;
	for(size_t i = 0; i < B->m_Tees.size(); i++)
	{
		const CTee &t = B->m_Tees[i];
		const CCollision &C = B->m_Maps[i]->m_Col;
		const uint8_t *Cats = B->m_Maps[i]->m_Cats.data();
		int cx = (int)std::floor(t.m_Pos.x / 32.0f);
		int cy = (int)std::floor(t.m_Pos.y / 32.0f);
		uint8_t *o = out + i * (size_t)oh * ow;
		for(int y = 0; y < oh; y++)
		{
			int ty = std::clamp(cy - oh / 2 + y, 0, C.m_Height - 1);
			for(int x = 0; x < ow; x++)
			{
				int tx = std::clamp(cx - ow / 2 + x, 0, C.m_Width - 1);
				o[y * ow + x] = Cats[ty * C.m_Width + tx];
			}
		}
	}
}

#include "teeverify.inl"
