// Main-World Injector v2 for Read-Only Firewall + In-Browser Sanitizer Tap
(() => {
  const mainWorldCode = `(() => {
    // 1. Strict Read-Only Network Firewall in Main World (idempotent)
    if (!window.__fkssjReadOnlyFirewallV2) {
      const origOpen = XMLHttpRequest.prototype.open;
      XMLHttpRequest.prototype.open = function (method, url, ...rest) {
        const m = String(method || "GET").toUpperCase();
        const u = String(url || "");
        const isInternalFingerprint = (m === "POST" && u.includes("/api/challenge/verify-fingerprint"));
        if (m !== "GET" && m !== "HEAD" && m !== "OPTIONS" && !isInternalFingerprint) {
          throw new Error("[READONLY_GUARD] Blocked XHR " + m);
        }
        this.__fkssjMethod = m;
        this.__fkssjUrl = u;
        return origOpen.call(this, method, url, ...rest);
      };
      const origFetch = window.fetch;
      if (origFetch) {
        window.fetch = function (input, init) {
          const m = String((init && init.method) || (input && input.method) || "GET").toUpperCase();
          if (m !== "GET" && m !== "HEAD" && m !== "OPTIONS") {
            return Promise.reject(new Error("[READONLY_GUARD] Blocked fetch " + m));
          }
          return origFetch.call(this, input, init);
        };
      }
      window.__fkssjReadOnlyFirewallV2 = true;
    }

    // 2. Private Closure Anonymizer (shared across hot-reload if already created)
    const anon = (() => {
      const playerMap = new Map();
      const guildMap = new Map();
      const uidMap = new Map();
      const exactReplacements = new Map();
      let selfNick = null;
      let selfGuild = null;
      let playerSeq = 1;
      let guildSeq = 1;
      let uidSeq = 1001;

      const PROTECTED_TERMS = new Set([
        "微信", "抖音", "支付宝", "小程序", "官方", "在线", "离线", "已启用", "未启用",
        "托管休息中", "世界", "联盟", "系统", "私聊", "基地", "英雄", "藏品", "挑战",
        "活动", "福利", "城战", "疯狂水世界", "黑潮侵袭", "普通用户", "首页", "个人中心",
        "舰队1", "舰队2", "舰队3", "初等硅矿", "中等硅矿", "高等硅矿", "简单", "普通", "困难",
        "水之都", "铁锈湾", "风栖港", "万吨货轮", "中型货轮", "大型货轮", "小型货轮"
      ]);

      function registerExact(realVal, fakeVal) {
        if (realVal == null) return;
        const s = String(realVal).trim();
        if (!s || s.length < 2 || PROTECTED_TERMS.has(s)) return;
        if (/^\\d{1,4}$/.test(s)) return;
        if (!exactReplacements.has(s)) {
          exactReplacements.set(s, fakeVal);
        }
      }

      function mapUid(raw, prefix = "uid_") {
        if (raw == null || raw === "" || raw === 0 || raw === "0") return raw;
        const k = prefix + String(raw);
        if (!uidMap.has(k)) {
          const assigned = prefix + String(uidSeq++);
          uidMap.set(k, assigned);
          if (String(raw).length >= 5) registerExact(String(raw), assigned);
        }
        return uidMap.get(k);
      }

      function mapPlayerName(raw, isSelf = false) {
        if (raw == null) return raw;
        const s = String(raw).trim();
        if (!s || s === "-" || s === "无" || PROTECTED_TERMS.has(s)) return raw;
        if (isSelf || (selfNick && s === selfNick)) {
          selfNick = s;
          registerExact(s, "深海开拓者");
          return "深海开拓者";
        }
        if (!playerMap.has(s)) {
          const label = "海风猎手_" + String(playerSeq++).padStart(2, "0");
          playerMap.set(s, label);
          registerExact(s, label);
        }
        return playerMap.get(s);
      }

      function mapGuildName(raw, isSelf = false) {
        if (raw == null) return raw;
        const s = String(raw).trim();
        if (!s || s === "-" || s === "无" || s === "未加入" || PROTECTED_TERMS.has(s)) return raw;
        if (isSelf || (selfGuild && s === selfGuild)) {
          selfGuild = s;
          registerExact(s, "沧澜同盟");
          return "沧澜同盟";
        }
        if (!guildMap.has(s)) {
          const label = "潮汐同盟_" + String(guildSeq++).padStart(2, "0");
          guildMap.set(s, label);
          registerExact(s, label);
        }
        return guildMap.get(s);
      }

      function mapServerName(raw) {
        if (raw == null) return raw;
        const s = String(raw).trim();
        if (!s) return raw;
        registerExact(s, "101服");
        return "101服";
      }

      function scrubFreeText(str) {
        if (typeof str !== "string" || !str) return str;
        let out = str;
        const entries = [...exactReplacements.entries()].sort((a, b) => b[0].length - a[0].length);
        for (const [realStr, fakeStr] of entries) {
          if (realStr && out.includes(realStr)) {
            out = out.split(realStr).join(fakeStr);
          }
        }
        out = out.replace(/[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\\.[a-zA-Z]{2,}/g, "user@example.local");
        out = out.replace(/\\b1[3-9]\\d{9}\\b/g, "13800000000");
        out = out.replace(/Bearer\\s+[A-Za-z0-9._-]+/gi, "[REDACTED_TOKEN]");
        out = out.replace(/\\beyJ[A-Za-z0-9_-]{10,}\\.[A-Za-z0-9_-]{10,}\\.[A-Za-z0-9_-]{10,}\\b/g, "[REDACTED_JWT]");
        return out;
      }

      function harvestFromLiveDom() {
        const m = location.pathname.match(/\\/game-config\\/(\\d+)/);
        if (m && m[1]) registerExact(m[1], "10001");
        document.querySelectorAll(".navbar .user-info, .navbar .username, .navbar .ant-dropdown-trigger").forEach((el) => {
          const t = (el.textContent || "").trim();
          if (t && t.length >= 2 && t.length <= 32 && !t.includes("点数") && !t.includes("余额")) {
            registerExact(t, "local_user");
          }
        });
      }

      return { registerExact, mapUid, mapPlayerName, mapGuildName, mapServerName, scrubFreeText, harvestFromLiveDom };
    })();

    const CHAT_SAMPLES = {
      world: [
        "世界BOSS即将刷新，大家准备集结舰队",
        "高等硅矿刷新了，注意避开满编主力",
        "今日海商王航线利润不错，记得跑船"
      ],
      guild: [
        "推荐城市募兵已标记，大家优先交推荐城",
        "联盟互助材料已挂出，顺手点一下帮助",
        "今晚城战三舰队按既定指令集结防守"
      ],
      system: [
        "港口货轮装船完成，获得贸易奖励",
        "世界探索舰队已安全返航基地"
      ],
      private: [
        "互助材料已发，麻烦帮忙点一下",
        "收到，已经回帮了"
      ]
    };

    // Note: fromName / toName excluded here because world.map.fleets uses them for map locations (e.g. 铁锈湾 -> 万吨货轮)
    const PLAYER_NAME_KEYS = new Set([
      "nickname", "nickName", "playerName", "ownerName", "senderName", "sender",
      "leaderName", "attackerName", "defenderName", "occupantName", "occupierName",
      "targetName", "helperName", "username", "account_name", "followPlayer",
      "peerName", "author", "winnerName", "captainName", "roleName", "playerNick",
      "userNick", "occupier", "challenger", "leader"
    ]);

    const GUILD_NAME_KEYS = new Set([
      "guildName", "allianceName", "guild", "alliance", "ownerGuild", "ownerGuildName",
      "attackerGuild", "defenderGuild", "occupantGuild", "guildTag", "guildAbbr"
    ]);

    const ID_KEYS = new Set([
      "accountId", "account_id", "userId", "user_id", "playerId", "player_id", "pid",
      "uid", "peerId", "senderId", "ownerId", "leaderId", "attackerId", "defenderId",
      "guildId", "allianceId", "roleId", "openId", "unionId", "script_account_id"
    ]);

    const PLAYER_LIST_KEYS = new Set(["avoidPlayers", "safePlayers", "chasePlayers", "followPlayers"]);
    const GUILD_LIST_KEYS = new Set(["chaseGuilds", "safeGuilds", "avoidGuilds"]);

    const SERVER_NAME_KEYS = new Set(["serverName", "server_name", "serverLabel"]);
    const SERVER_ID_KEYS = new Set(["serverId", "server_id", "serverNo", "zoneId"]);

    function preHarvestFromObject(node) {
      if (!node || typeof node !== "object") return;
      if (Array.isArray(node)) {
        for (const item of node) preHarvestFromObject(item);
        return;
      }
      for (const [k, v] of Object.entries(node)) {
        if (v == null) continue;
        if (typeof v === "string") {
          if (PLAYER_NAME_KEYS.has(k) && v.trim()) anon.mapPlayerName(v, false);
          else if (GUILD_NAME_KEYS.has(k) && v.trim()) anon.mapGuildName(v, false);
          else if (SERVER_NAME_KEYS.has(k) && v.trim()) anon.mapServerName(v);
          else if (ID_KEYS.has(k) && v.trim()) anon.mapUid(v, k.toLowerCase().includes("guild") ? "guild_" : "uid_");
        } else if (typeof v === "number") {
          if (ID_KEYS.has(k)) anon.mapUid(v, k.toLowerCase().includes("guild") ? "guild_" : "uid_");
        } else if (typeof v === "object") {
          preHarvestFromObject(v);
        }
      }
    }

    function sanitizeChatObject(chat) {
      const res = {};
      let idx = 0;
      for (const [k, v] of Object.entries(chat)) {
        if (k === "cursor") {
          res[k] = typeof v === "string" ? "chat_cur_1001" : v;
        } else if (k === "peers" && Array.isArray(v)) {
          res[k] = v.map((p, i) => {
            const c = sanitizeRuntimeNode(p, "peers", "chat.peers[" + i + "]");
            if (c && typeof c === "object") {
              c.peerId = anon.mapUid(p?.peerId ?? ("p" + i), "peer_");
              if ("name" in c) c.name = anon.mapPlayerName(p.name, false);
              if ("nickname" in c) c.nickname = anon.mapPlayerName(p.nickname, false);
            }
            return c;
          });
        } else if ((k === "messages" || k === "upsert") && Array.isArray(v)) {
          res[k] = v.slice(0, 12).map((msg, i) => {
            const ch = ["world", "guild", "system", "private"].includes(msg?.channel) ? msg.channel : "world";
            const pool = CHAT_SAMPLES[ch] || CHAT_SAMPLES.world;
            const sampleText = pool[(idx++) % pool.length];
            const cleaned = sanitizeRuntimeNode(msg, k, "chat." + k + "[" + i + "]");
            if (cleaned && typeof cleaned === "object") {
              for (const tk of ["content", "text", "message", "msg", "body"]) {
                if (tk in cleaned && typeof cleaned[tk] === "string") cleaned[tk] = sampleText;
              }
              if ("id" in cleaned) cleaned.id = "msg_" + String(1001 + i);
            }
            return cleaned;
          });
        } else if (k === "order" && Array.isArray(v)) {
          const count = Math.min(v.length, 12);
          res[k] = Array.from({ length: count }, (_, i) => "msg_" + String(1001 + i));
        } else {
          res[k] = sanitizeRuntimeNode(v, k, "chat." + k);
        }
      }
      return res;
    }

    function sanitizeRuntimeNode(node, parentKey = "", path = "") {
      if (node == null) return node;
      if (typeof node === "string") return anon.scrubFreeText(node);
      if (typeof node !== "object") return node;
      if (Array.isArray(node)) {
        return node.map((item, idx) => sanitizeRuntimeNode(item, parentKey, path + "[" + idx + "]"));
      }

      const out = {};
      for (const [k, v] of Object.entries(node)) {
        const curPath = path ? path + "." + k : k;
        if (/^(token|accessToken|refreshToken|cookie|authorization|password|bindTicket|secret|phone|email)$/i.test(k)) {
          continue;
        }
        if (v == null) {
          out[k] = v;
          continue;
        }
        if (k === "chat" && typeof v === "object" && !Array.isArray(v)) {
          out[k] = sanitizeChatObject(v);
          continue;
        }
        if (PLAYER_LIST_KEYS.has(k)) {
          out[k] = Array.isArray(v) ? v.map((x) => anon.mapPlayerName(String(x), false)) : (typeof v === "string" && v.trim() ? "海风猎手_01" : v);
          continue;
        }
        if (GUILD_LIST_KEYS.has(k)) {
          out[k] = Array.isArray(v) ? v.map((x) => (typeof x === "string" ? anon.mapGuildName(x, false) : x)) : v;
          continue;
        }
        if (k === "value" && typeof node.label === "string") {
          const lbl = node.label.trim();
          if (/^(角色|昵称|玩家|账号|名称|领主|指挥官)$/.test(lbl)) {
            out[k] = anon.mapPlayerName(String(v), true);
            continue;
          }
          if (/^(联盟|公会|所属联盟)$/.test(lbl)) {
            out[k] = anon.mapGuildName(String(v), true);
            continue;
          }
          if (/^(区服|服务器|大区)$/.test(lbl)) {
            out[k] = "101服";
            continue;
          }
          if (/^(ID|角色ID|玩家ID|账号ID|UID)$/i.test(lbl)) {
            out[k] = "10001";
            continue;
          }
        }
        if (PLAYER_NAME_KEYS.has(k) && typeof v === "string") {
          out[k] = anon.mapPlayerName(v, false);
          continue;
        }
        if (k === "name" && typeof v === "string") {
          if (/\\.(rankList|rankTabs\\[\\d+\\]\\.items|peers|players|members|attackers|defenders|occupants)\\[\\d+\\]\\.name$/.test(curPath)) {
            out[k] = anon.mapPlayerName(v, false);
            continue;
          }
          out[k] = anon.scrubFreeText(v);
          continue;
        }
        if (GUILD_NAME_KEYS.has(k) && typeof v === "string") {
          out[k] = anon.mapGuildName(v, false);
          continue;
        }
        if (SERVER_NAME_KEYS.has(k)) {
          out[k] = "101服";
          continue;
        }
        if (SERVER_ID_KEYS.has(k)) {
          out[k] = typeof v === "number" ? 101 : "101";
          continue;
        }
        if (ID_KEYS.has(k)) {
          if (k === "accountId" || k === "account_id") {
            out[k] = typeof v === "number" ? 10001 : "10001";
          } else {
            out[k] = anon.mapUid(v, k.toLowerCase().includes("guild") ? "guild_" : "uid_");
          }
          continue;
        }
        if ((k === "epoch" || k === "revision" || k === "liveCursor" || k === "nextCursor" || k === "cursor") && typeof v === "string") {
          out[k] = anon.scrubFreeText(v).replace(/\\b\\d{5,12}\\b/g, "10001");
          continue;
        }
        out[k] = sanitizeRuntimeNode(v, k, curPath);
      }
      return out;
    }

    function harvestAccountsList(rawJson) {
      const list = Array.isArray(rawJson?.data)
        ? rawJson.data
        : Array.isArray(rawJson?.data?.accounts)
        ? rawJson.data.accounts
        : [];
      for (const acc of list) {
        if (!acc || typeof acc !== "object") continue;
        if (acc.id != null) anon.registerExact(String(acc.id), "10001");
        if (acc.username) anon.registerExact(String(acc.username), "local_profile_01");
        if (acc.nickname) anon.mapPlayerName(String(acc.nickname), true);
        if (acc.server_name) anon.mapServerName(String(acc.server_name));
        if (acc.roleCard?.nickname) anon.mapPlayerName(String(acc.roleCard.nickname), true);
        if (acc.roleCard?.guildName) anon.mapGuildName(String(acc.roleCard.guildName), true);
        if (acc.roleCard?.serverName) anon.mapServerName(String(acc.roleCard.serverName));
      }
    }

    function extractRoleEntityCatalog(rawJson) {
      const results = rawJson?.data?.results;
      const item = Array.isArray(results) ? results[0] : rawJson?.data;
      if (!item || typeof item !== "object") return null;

      if (item.id != null) anon.registerExact(String(item.id), "10001");
      const rc = item.record?.roleCard || item.projection?.roleCard || item.roleCard;
      const pl = item.record?.player || item.projection?.player || item.player;
      if (pl?.nickName || pl?.nickname) anon.mapPlayerName(pl.nickName || pl.nickname, true);
      if (rc?.nickname || rc?.nickName) anon.mapPlayerName(rc.nickname || rc.nickName, true);
      if (rc?.guildName) anon.mapGuildName(rc.guildName, true);
      if (rc?.serverName) anon.mapServerName(rc.serverName);

      const fm = item.record?.formation || item.projection?.formation || item.formation;
      if (!fm || typeof fm !== "object") return null;

      const presets = Array.isArray(fm.presets)
        ? fm.presets.map((p) => ({
            id: p.id,
            name: p.name,
            ...(p.unlocked !== undefined ? { unlocked: true } : {}),
            slots: Array.isArray(p.slots)
              ? p.slots.map((s) => ({
                  index: s.index,
                  pos: s.pos ? { x: s.pos.x, y: s.pos.y } : null,
                  ...(s.role ? { role: s.role } : {})
                }))
              : []
          }))
        : [];

      const heroes = Array.isArray(fm.heroes)
        ? fm.heroes.map((h) => {
            const entry = {};
            for (const key of ["heroId", "id", "name", "profession", "job", "class", "camp", "faction", "quality", "rarity", "color"]) {
              if (h && h[key] !== undefined) entry[key] = h[key];
            }
            return entry;
          })
        : [];

      const pets = Array.isArray(fm.pets)
        ? fm.pets.map((p, idx) => {
            const entry = { uid: "pet_seed_" + String(idx + 1) };
            for (const key of ["petId", "id", "speciesId", "name", "quality", "rarity", "color"]) {
              if (p && p[key] !== undefined && key !== "uid") entry[key] = p[key];
            }
            return entry;
          })
        : [];

      return {
        maxHeroes: Number(fm.maxHeroes) || 5,
        presetsCount: presets.length,
        heroesCount: heroes.length,
        petsCount: pets.length,
        presets,
        heroes,
        pets
      };
    }

    const captureStore = window.__fkssjStoreV2 || {
      optionsGlobal: null,
      optionsScoped: null,
      worldMaps: {},
      roleEntityCatalog: null,
      evtState: null,
      evtHistory: null,
      tapLog: []
    };
    Object.defineProperty(window, "__fkssjStoreV2", {
      value: captureStore,
      enumerable: false,
      configurable: true
    });

    // Install or upgrade XHR listener dispatch function
    window.__fkssjHandleXhrLoad = function (xhr) {
      try {
        const rawUrl = String(xhr.responseURL || xhr.__fkssjUrl || "");
        if (!rawUrl.includes("/api/")) return;
        const u = new URL(rawUrl, location.origin);
        const pathname = u.pathname;
        if (xhr.status !== 200) return;
        const rawText = (xhr.responseType === "" || xhr.responseType === "text")
          ? xhr.responseText
          : (typeof xhr.response === "string" ? xhr.response : JSON.stringify(xhr.response));
        if (!rawText) return;

        if (pathname === "/api/game-accounts/list") {
          harvestAccountsList(JSON.parse(rawText));
          captureStore.tapLog.push({ endpoint: "list(harvest-only)", ts: Date.now() });
          return;
        }
        if (pathname === "/api/game-accounts/player_records") {
          const cat = extractRoleEntityCatalog(JSON.parse(rawText));
          if (cat && (cat.presetsCount > 0 || cat.heroesCount > 0)) {
            captureStore.roleEntityCatalog = cat;
          }
          captureStore.tapLog.push({
            endpoint: "player_records(entity-catalog)",
            presets: cat?.presetsCount || 0,
            heroes: cat?.heroesCount || 0,
            pets: cat?.petsCount || 0,
            ts: Date.now()
          });
          return;
        }
        if (pathname === "/api/game-config/options") {
          const parsed = JSON.parse(rawText);
          const hasAcc = u.searchParams.has("accountId");
          const cleaned = sanitizeRuntimeNode(parsed);
          if (hasAcc) {
            captureStore.optionsScoped = cleaned;
            captureStore.tapLog.push({ endpoint: "options(scoped)", keys: Object.keys(cleaned?.data || {}), ts: Date.now() });
          } else {
            captureStore.optionsGlobal = cleaned;
            captureStore.tapLog.push({ endpoint: "options(global)", keys: Object.keys(cleaned?.data || {}), ts: Date.now() });
          }
          return;
        }
        if (pathname === "/api/game-config/world-map") {
          const parsed = JSON.parse(rawText);
          const scId = String(u.searchParams.get("scenarioId") || parsed?.data?.id || "unknown");
          const cleaned = sanitizeRuntimeNode(parsed);
          captureStore.worldMaps[scId] = cleaned;
          captureStore.tapLog.push({
            endpoint: "world-map",
            scenarioId: scId,
            cities: cleaned?.data?.cities?.length || 0,
            territoryRuns: cleaned?.data?.territoryRuns?.length || 0,
            ts: Date.now()
          });
          return;
        }
        if (pathname === "/api/game-accounts/evt-state") {
          const parsed = JSON.parse(rawText);
          anon.harvestFromLiveDom();
          preHarvestFromObject(parsed);
          const cleaned = sanitizeRuntimeNode(parsed);
          const newCount = Object.keys(cleaned?.data?.modules || {}).length;
          const prevCount = Object.keys(captureStore.evtState?.data?.modules || {}).length;
          // Never overwrite a richer initial snapshot with a smaller incremental delta poll!
          if (!captureStore.evtState || newCount >= prevCount || !u.searchParams.has("stateVersion")) {
            captureStore.evtState = cleaned;
          }
          captureStore.tapLog.push({
            endpoint: "evt-state",
            protocol: cleaned?.data?.protocol,
            modules: newCount,
            keptModules: Object.keys(captureStore.evtState?.data?.modules || {}).length,
            ts: Date.now()
          });
          return;
        }
        if (pathname === "/api/game-accounts/evt-history") {
          const parsed = JSON.parse(rawText);
          anon.harvestFromLiveDom();
          preHarvestFromObject(parsed);
          const cleaned = sanitizeRuntimeNode(parsed);
          const mod = u.searchParams.get("module");
          const dir = u.searchParams.get("direction");
          const newLen = cleaned?.data?.events?.length || 0;
          const prevLen = captureStore.evtHistory?.data?.events?.length || 0;
          // Keep full global older page (200 events) rather than newer incremental polls
          if (!mod && dir !== "newer" && newLen >= prevLen) {
            captureStore.evtHistory = cleaned;
          } else if (!captureStore.evtHistory && newLen > 0) {
            captureStore.evtHistory = cleaned;
          }
          captureStore.tapLog.push({
            endpoint: "evt-history",
            dir,
            module: mod || null,
            events: newLen,
            keptEvents: captureStore.evtHistory?.data?.events?.length || 0,
            ts: Date.now()
          });
          return;
        }
      } catch (err) {
        captureStore.tapLog.push({ endpoint: "error", msg: String(err?.message || err).slice(0, 100), ts: Date.now() });
      }
    };

    if (!window.__fkssjXhrSendHookedV2) {
      const prevSend = XMLHttpRequest.prototype.send;
      XMLHttpRequest.prototype.send = function (...args) {
        this.addEventListener("load", () => {
          if (window.__fkssjHandleXhrLoad) window.__fkssjHandleXhrLoad(this);
        });
        return prevSend.apply(this, args);
      };
      window.__fkssjXhrSendHookedV2 = true;
    }

    // Walk Vue 3 internal vnode tree to find WorldMapOverview component instance and toggle map.visible / scenarioId in memory
    function findVueComponentByName(vnode, targetName, seen = new Set()) {
      if (!vnode || typeof vnode !== "object" || seen.has(vnode)) return null;
      seen.add(vnode);
      const comp = vnode.component;
      if (comp) {
        const name = comp.type?.__name || comp.type?.name;
        if (name === targetName) return comp;
        const foundSub = findVueComponentByName(comp.subTree, targetName, seen);
        if (foundSub) return foundSub;
      }
      if (Array.isArray(vnode.children)) {
        for (const ch of vnode.children) {
          const found = findVueComponentByName(ch, targetName, seen);
          if (found) return found;
        }
      }
      if (Array.isArray(vnode.dynamicChildren)) {
        for (const ch of vnode.dynamicChildren) {
          const found = findVueComponentByName(ch, targetName, seen);
          if (found) return found;
        }
      }
      if (vnode.suspense?.activeBranch) {
        const found = findVueComponentByName(vnode.suspense.activeBranch, targetName, seen);
        if (found) return found;
      }
      return null;
    }

    function setWorldMapPreview(visible, scenarioId) {
      const rootVnode = document.querySelector("#app")?.__vue_app__?._container?._vnode;
      const comp = findVueComponentByName(rootVnode, "WorldMapOverview");
      if (!comp || !comp.props?.map) return { found: false };
      comp.props.map.visible = visible;
      if (scenarioId !== undefined) comp.props.map.scenarioId = scenarioId;
      return { found: true, visible: comp.props.map.visible, scenarioId: comp.props.map.scenarioId };
    }

    function redactDomForScreenshot() {
      anon.harvestFromLiveDom();
      let replacedNodes = 0;

      // Harvest any marching fleet nicknames / guild names currently rendered in WorldMapOverview before scrubbing!
      document.querySelectorAll(".wm-march-row").forEach((row) => {
        const spans = row.querySelectorAll("span");
        if (spans[0]?.textContent) {
          const g = spans[0].textContent.trim();
          if (g && !/^潮汐同盟_|^沧澜同盟$/.test(g)) anon.mapGuildName(g, false);
        }
        if (spans[1]?.textContent) {
          const parts = spans[1].textContent.split("·");
          if (parts[0]) {
            const p = parts[0].trim();
            if (p && !/^海风猎手_|^深海开拓者$/.test(p)) anon.mapPlayerName(p, false);
          }
        }
      });
      document.querySelectorAll(".wm-legend button[data-guild-index]").forEach((btn) => {
        const txt = (btn.textContent || "").replace(/（我盟）|\\d+/g, "").trim();
        if (txt && txt !== "全部" && !/^潮汐同盟_|^沧澜同盟$/.test(txt)) {
          anon.mapGuildName(txt, btn.textContent.includes("（我盟）"));
        }
      });

      document.querySelectorAll(".navbar *").forEach((el) => {
        if (el.children.length === 0 && el.textContent) {
          const orig = el.textContent;
          let next = anon.scrubFreeText(orig);
          next = next.replace(/点数[:：\\s]*[0-9.,]+/g, "点数: --");
          next = next.replace(/余额[:：\\s]*[0-9.,]+/g, "余额: --");
          if (next !== orig) {
            el.textContent = next;
            replacedNodes++;
          }
        }
      });

      const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
      let node;
      while ((node = walker.nextNode())) {
        const val = node.nodeValue;
        if (!val || !val.trim()) continue;
        const parent = node.parentElement;
        if (!parent) continue;
        const tag = parent.tagName;
        if (tag === "SCRIPT" || tag === "STYLE") continue;

        let next = anon.scrubFreeText(val);
        if (parent.closest(".evt-chat-msg, .chat-message, .chat-content, .evt-chat-text, [class*='chat-msg'], [class*='msg-text'], [class*='msg-content']")) {
          if (!/^(世界|联盟|系统|私聊|\\d{2}:\\d{2}(:\\d{2})?)$/.test(next.trim())) {
            next = "【脱敏示例消息】舰队集结与日常互助同步正常";
          }
        }
        if (parent.closest("[class*='chat-sender'], [class*='msg-sender'], [class*='peer-name'], [class*='chat-user']")) {
          next = "海风猎手_01";
        }
        // Scrub expiry timestamps / platform account numbers on home cards
        next = next.replace(/202\\d-\\d{2}-\\d{2}\\s+\\d{2}:\\d{2}(:\\d{2})?/g, "2026-12-31 00:00");
        next = next.replace(/(ID[:：#\\s]*)\\d{4,}/gi, "$110001");
        next = next.replace(/#\\d{5,}/g, "#10001");
        if (next !== val) {
          node.nodeValue = next;
          replacedNodes++;
        }
      }

      document.querySelectorAll("input, textarea").forEach((inp) => {
        if (inp.value && typeof inp.value === "string") {
          const nv = anon.scrubFreeText(inp.value);
          if (nv !== inp.value) {
            inp.value = nv;
            replacedNodes++;
          }
        }
      });

      return { replacedNodes };
    }

    if (window.__fkssjBridgeHandlerV2) {
      window.removeEventListener("__fkssj_bridge_req", window.__fkssjBridgeHandlerV2);
    }
    window.__fkssjBridgeHandlerV2 = () => {
      let detail = {};
      try {
        detail = JSON.parse(document.documentElement.getAttribute("data-fkssj-req") || "{}");
      } catch {}
      const cmd = detail.cmd;
      let payload = null;
      if (cmd === "summary") {
        payload = {
          hasGlobal: Boolean(captureStore.optionsGlobal),
          hasScoped: Boolean(captureStore.optionsScoped),
          worldMapIds: Object.keys(captureStore.worldMaps),
          hasRoleCatalog: Boolean(captureStore.roleEntityCatalog),
          hasEvtState: Boolean(captureStore.evtState),
          evtStateModules: Object.keys(captureStore.evtState?.data?.modules || {}).length,
          hasEvtHistory: Boolean(captureStore.evtHistory),
          evtHistoryCount: captureStore.evtHistory?.data?.events?.length || 0,
          tapLogCount: captureStore.tapLog.length,
          recentTap: captureStore.tapLog.slice(-10)
        };
      } else if (cmd === "get_key") {
        payload = captureStore[detail.key] ?? null;
      } else if (cmd === "redact_dom") {
        payload = redactDomForScreenshot();
      } else if (cmd === "world_map_preview") {
        payload = setWorldMapPreview(detail.visible, detail.scenarioId);
      } else if (cmd === "reset_evt") {
        captureStore.evtState = null;
        captureStore.evtHistory = null;
        payload = { reset: true };
      }
      let holder = document.getElementById("__fkssj_bridge_out");
      if (!holder) {
        holder = document.createElement("script");
        holder.type = "application/json";
        holder.id = "__fkssj_bridge_out";
        document.documentElement.appendChild(holder);
      }
      holder.textContent = JSON.stringify(payload);
    };
    window.addEventListener("__fkssj_bridge_req", window.__fkssjBridgeHandlerV2);

    anon.harvestFromLiveDom();
    document.documentElement.setAttribute("data-fkssj-tap", "v2_active");
  })();`;

  const s = document.createElement("script");
  s.textContent = mainWorldCode;
  document.documentElement.appendChild(s);
  s.remove();

  return JSON.stringify({
    injected: true,
    tapAttr: document.documentElement.getAttribute("data-fkssj-tap"),
    route: location.pathname.replace(/\d+/g, ":id")
  });
})();
