package dev.kizuna.meridian.sounds;

import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.io.UncheckedIOException;
import java.nio.charset.StandardCharsets;
import java.util.HashSet;
import java.util.Objects;
import java.util.Set;
import net.fabricmc.fabric.api.gametest.v1.GameTest;
import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.gametest.framework.GameTestHelper;

/** 登记、sounds.json、ogg 文件、中英字幕四处对得上，一个文件只归一个事件。 */
public final class SoundsGameTest {
    private static final String ASSETS = "/assets/meridian_sounds/";
    private static final int VORBIS_HEADER = 29;
    private static final int CHANNELS_AT = 7;

    @GameTest
    public void everyEventIsRegisteredAndPlayable(GameTestHelper test) {
        JsonObject sounds = json("sounds.json");
        JsonObject chinese = json("lang/zh_cn.json");
        JsonObject english = json("lang/en_us.json");
        test.assertTrue(sounds.keySet().equals(Set.copyOf(MeridianSounds.names())), "事件名单和 sounds.json 不一致");
        Set<String> used = new HashSet<>();
        for (String name : sounds.keySet()) {
            test.assertTrue(BuiltInRegistries.SOUND_EVENT.containsKey(MeridianSounds.id(name)), name + " 没登记");
            test.assertTrue(MeridianSounds.get(name).location().equals(MeridianSounds.id(name)), name + " 取到别的事件");
            JsonObject event = sounds.getAsJsonObject(name);
            String subtitle = event.get("subtitle").getAsString();
            test.assertTrue(chinese.has(subtitle) && english.has(subtitle), name + " 缺字幕");
            for (JsonElement sound : event.getAsJsonArray("sounds")) {
                String file = (sound.isJsonObject() ? sound.getAsJsonObject().get("name") : sound).getAsString();
                test.assertTrue(used.add(file), file + " 被两个事件用");
                checkMonoVorbis(test, file);
            }
        }
        test.succeed();
    }

    @GameTest
    public void unknownNameFailsLoudly(GameTestHelper test) {
        try {
            MeridianSounds.get("no.such.event");
        } catch (NullPointerException expected) {
            test.succeed();
            return;
        }
        throw new IllegalStateException("写错的事件名没有报错");
    }

    /** 立体声的文件在游戏里没有远近，所以一律单声道。 */
    private static void checkMonoVorbis(GameTestHelper test, String file) {
        String path = ASSETS + "sounds/" + file.substring(file.indexOf(':') + 1) + ".ogg";
        try (InputStream stream = SoundsGameTest.class.getResourceAsStream(path)) {
            test.assertTrue(stream != null, "缺文件 " + path);
            byte[] page = stream.readNBytes(2 * VORBIS_HEADER);
            String head = new String(page, StandardCharsets.ISO_8859_1);
            int at = head.indexOf("\u0001vorbis");
            test.assertTrue(head.startsWith("OggS") && at > 0, path + " 不是 ogg vorbis");
            test.assertTrue(page[at + CHANNELS_AT + 4] == 1, path + " 不是单声道");
        } catch (IOException failure) {
            throw new UncheckedIOException(failure);
        }
    }

    private static JsonObject json(String name) {
        var stream = Objects.requireNonNull(SoundsGameTest.class.getResourceAsStream(ASSETS + name), name);
        try (var reader = new InputStreamReader(stream, StandardCharsets.UTF_8)) {
            return JsonParser.parseReader(reader).getAsJsonObject();
        } catch (IOException failure) {
            throw new UncheckedIOException(failure);
        }
    }
}
