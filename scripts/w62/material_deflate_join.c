/* Combine independent raw DEFLATE streams into one RFC 1951 ZIP member. */
#include <limits.h>
#include <stdint.h>
#include <string.h>
#include <zlib.h>

/* Z_BLOCK returns at the end of each stored, fixed, or dynamic block, before
 * consuming the next BFINAL. The final boundary still includes the exact
 * unused bit count in its last input byte. */
static int locate_final_block(z_stream *stream, const unsigned char *input,
                              size_t length, size_t *header_bit, size_t *end_bit,
                              uLong *crc)
{
    unsigned char decoded[65536];
    size_t start = 0;
    int status = inflateReset(stream);
    if (status != Z_OK)
        return status;
    stream->next_in = (Bytef *)input;
    stream->avail_in = (uInt)length;

    for (;;) {
        stream->next_out = decoded;
        stream->avail_out = sizeof decoded;
        status = inflate(stream, Z_BLOCK);
        const uInt count = (uInt)sizeof decoded - stream->avail_out;
        if (count)
            *crc = crc32(*crc, decoded, count);
        if (status != Z_OK && status != Z_BUF_ERROR)
            return status == Z_STREAM_END ? Z_DATA_ERROR : status;
        if (stream->data_type & 128) {
            const size_t consumed = (length - stream->avail_in) * 8;
            const unsigned unused = (unsigned)stream->data_type & 63;
            if (unused > 7 || consumed < unused || consumed - unused <= start)
                return Z_DATA_ERROR;
            const size_t end = consumed - unused;
            if (stream->data_type & 64) {
                *header_bit = start;
                *end_bit = end;
                return Z_OK;
            }
            start = end;
        } else if (status == Z_BUF_ERROR) {
            return Z_DATA_ERROR;
        }
    }
}

/* blocks is a host array of count non-overlapping input slots of stride bytes.
 * output is a separate host allocation. On success written and decoded_crc
 * describe the compressed result and the concatenated uncompressed bytes. */
int w62_join_deflate(const unsigned char *blocks, size_t stride,
                     const size_t *sizes, size_t count, unsigned char *output,
                     size_t capacity, size_t *written, uint32_t *decoded_crc)
{
    if (!written || !decoded_crc)
        return Z_STREAM_ERROR;
    *written = 0;
    *decoded_crc = 0;
    if (!blocks || !sizes || !output || !count || !stride || count > SIZE_MAX / stride)
        return Z_STREAM_ERROR;

    z_stream stream = {0};
    int status = inflateInit2(&stream, -15);
    if (status != Z_OK)
        return status;

    size_t cursor = 0;
    uLong crc = crc32(0, Z_NULL, 0);
    for (size_t i = 0; i < count; ++i) {
        const size_t n = sizes[i];
        if (!n || n > stride || n > UINT_MAX || n > (SIZE_MAX - 10) / 8) {
            status = Z_STREAM_ERROR;
            break;
        }
        const unsigned char *input = blocks + i * stride;
        size_t header, end;
        status = locate_final_block(&stream, input, n, &header, &end, &crc);
        if (status != Z_OK)
            break;

        if (i == count - 1) {
            if (n > capacity - cursor) {
                status = Z_BUF_ERROR;
                break;
            }
            memcpy(output + cursor, input, n);
            cursor += n;
            break;
        }

        /* Clear the preceding final bit, then start an empty nonfinal stored
         * block exactly at its EOB. Its three zero header bits, alignment
         * padding and LEN/NLEN leave the following input byte-aligned. This
         * preserves the alignment expected by its own stored blocks. */
        const size_t bytes = (end + 7) / 8;
        const size_t padded = (end + 3 + 7) / 8;
        if (padded > capacity - cursor || capacity - cursor - padded < 4) {
            status = Z_BUF_ERROR;
            break;
        }
        unsigned char *part = output + cursor;
        memcpy(part, input, bytes);
        part[header / 8] &= (unsigned char)~(1u << (header % 8));
        if (end % 8)
            part[bytes - 1] &= (unsigned char)((1u << (end % 8)) - 1u);
        if (padded > bytes)
            part[bytes] = 0;
        memcpy(part + padded, "\x00\x00\xff\xff", 4);
        cursor += padded + 4;
    }
    inflateEnd(&stream);
    if (status == Z_OK) {
        *written = cursor;
        *decoded_crc = (uint32_t)crc;
    }
    return status;
}
