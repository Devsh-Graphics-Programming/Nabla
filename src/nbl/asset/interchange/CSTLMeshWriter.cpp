// Copyright (C) 2019 - DevSH Graphics Programming Sp. z O.O.
// This file is part of the "Nabla Engine" and was originally part of the "Irrlicht Engine"
// For conditions of distribution and use, see copyright notice in nabla.h
// See the original file in irrlicht source for authors
#include "nbl/system/ISystem.h"
#include "nbl/system/IFile.h"

#include "CSTLMeshWriter.h"
#include "nbl/asset/format/encodePixels.h"
#include "nbl/builtin/hlsl/shapes/triangle.hlsl"

using namespace nbl;
using namespace nbl::asset;

#ifdef _NBL_COMPILE_WITH_STL_WRITER_
constexpr auto POSITION_ATTRIBUTE = 0;
constexpr auto COLOR_ATTRIBUTE = 1;
constexpr auto UV_ATTRIBUTE = 2;
constexpr auto NORMAL_ATTRIBUTE = 3;

CSTLMeshWriter::CSTLMeshWriter()
{
	#ifdef _NBL_DEBUG
	setDebugName("CSTLMeshWriter");
	#endif
}


CSTLMeshWriter::~CSTLMeshWriter()
{
}

//! writes a mesh
bool CSTLMeshWriter::writeAsset(system::IFile* _file, const SAssetWriteParams& _params, IAssetWriterOverride* _override)
{
    if (!_override)
        getDefaultOverride(_override);

    SAssetWriteContext inCtx{_params, _file};

    const asset::ICPUMesh* mesh =
#   ifndef _NBL_DEBUG
        static_cast<const asset::ICPUMesh*>(_params.rootAsset);
#   else
        dynamic_cast<const asset::ICPUMesh*>(_params.rootAsset);
#   endif
    assert(mesh);

	system::IFile* file = _override->getOutputFile(_file, inCtx, {mesh, 0u});

	if (!file)
		return false;

	SContext context = { SAssetWriteContext{ inCtx.params, file} };

	_params.logger.log("WRITING STL: writing the file %s", system::ILogger::ELL_INFO, file->getFileName().string().c_str());

    const asset::E_WRITER_FLAGS flags = _override->getAssetWritingFlags(context.writeContext, mesh, 0u);
	if (flags & asset::EWF_BINARY)
		return writeMeshBinary(mesh, &context);
	else
		return writeMeshASCII(mesh, &context);
}

namespace
{
template <class I>
inline void writeFacesBinary(const asset::ICPUMeshBuffer* buffer, const bool& noIndices, system::IFile* file, uint32_t _colorVaid, IAssetWriter::SAssetWriteContext* context, size_t* fileOffset)
{
	auto& inputParams = buffer->getPipeline()->getCachedCreationParams().vertexInput;
	bool hasColor = inputParams.enabledAttribFlags & hlsl::createBitmask({ COLOR_ATTRIBUTE });
    const asset::E_FORMAT colorType = static_cast<asset::E_FORMAT>(hasColor ? inputParams.attributes[COLOR_ATTRIBUTE].format : asset::EF_UNKNOWN);

    const uint32_t indexCount = buffer->getIndexCount();
    for (uint32_t j = 0u; j < indexCount; j += 3u)
    {
        I idx[3];
        for (uint32_t i = 0u; i < 3u; ++i)
        {
            if (noIndices)
                idx[i] = j + i;
            else
                idx[i] = ((I*)buffer->getIndices())[j + i];
        }

        hlsl::float32_t4 v[3];
        for (uint32_t i = 0u; i < 3u; ++i)
            v[i] = buffer->getPosition(idx[i]);

        uint16_t color = 0u;
        if (hasColor)
        {
            if (asset::isIntegerFormat(colorType))
            {
                uint32_t res[4];
                for (uint32_t i = 0u; i < 3u; ++i)
                {
                    uint32_t d[4];
                    buffer->getAttribute(d, _colorVaid, idx[i]);
                    res[0] += d[0]; res[1] += d[1]; res[2] += d[2];
                }
                // the integer encode takes 5 bit channels in BGRA order
                const uint64_t bgra[4] = { (res[2]/3)>>3, (res[1]/3)>>3, (res[0]/3)>>3, 1u };
                asset::encodePixels<asset::EF_A1R5G5B5_UNORM_PACK16,uint64_t>(&color, bgra);
            }
            else
            {
                hlsl::float32_t4 res = hlsl::float32_t4(0.f);
                for (uint32_t i = 0u; i < 3u; ++i)
                {
                    hlsl::float32_t4 d = hlsl::float32_t4(0.f);
                    buffer->getAttribute(d, _colorVaid, idx[i]);
                    res += d;
                }
                res /= 3.f;
                const double rgba[4] = { res.x, res.y, res.z, 1.0 };
                asset::encodePixels<asset::EF_A1R5G5B5_UNORM_PACK16,double>(&color, rgba);
            }
        }

		hlsl::float32_t3 vertex1 = hlsl::float32_t3(v[2]);
		hlsl::float32_t3 vertex2 = hlsl::float32_t3(v[1]);
		hlsl::float32_t3 vertex3 = hlsl::float32_t3(v[0]);
		hlsl::float32_t3 normal = hlsl::shapes::util::triangleNormal(vertex3, vertex2, vertex1);

		auto flipVectors = [&]()
		{
			vertex1.x = -vertex1.x;
			vertex2.x = -vertex2.x;
			vertex3.x = -vertex3.x;
			normal = hlsl::shapes::util::triangleNormal(vertex1, vertex2, vertex3);
		};

		if (!(context->params.flags & E_WRITER_FLAGS::EWF_MESH_IS_RIGHT_HANDED))
			flipVectors();

		{
			system::IFile::success_t success;;
			file->write(success, &normal, *fileOffset, 12);
	
			*fileOffset += success.getBytesProcessed();
		}

		{
			system::IFile::success_t success;;
			file->write(success, &vertex1, *fileOffset, 12);
	
			*fileOffset += success.getBytesProcessed();
		}

		{
			system::IFile::success_t success;;
			file->write(success, &vertex2, *fileOffset, 12);
	
			*fileOffset += success.getBytesProcessed();
		}

		{
			system::IFile::success_t success;;
			file->write(success, &vertex3, *fileOffset, 12);
	
			*fileOffset += success.getBytesProcessed();
		}

		{
			system::IFile::success_t success;;
			file->write(success, &color, *fileOffset, 2); // saving color using non-standard VisCAM/SolidView trick
	
			*fileOffset += success.getBytesProcessed();
		}
    }
}
}

bool CSTLMeshWriter::writeMeshBinary(const asset::ICPUMesh* mesh, SContext* context)
{
	// write STL MESH header
    const char headerTxt[] = "Irrlicht-baw Engine";
    constexpr size_t HEADER_SIZE = 80u;

	{
		system::IFile::success_t success;;
		context->writeContext.outputFile->write(success, headerTxt, context->fileOffset, sizeof(headerTxt));

		context->fileOffset += success.getBytesProcessed();
	}

	const std::string name = context->writeContext.outputFile->getFileName().filename().replace_extension().string(); // TODO: check it
	const int32_t sizeleft = HEADER_SIZE - sizeof(headerTxt) - name.size();

	if (sizeleft < 0)
	{
		system::IFile::success_t success;;
		context->writeContext.outputFile->write(success, name.c_str(), context->fileOffset, HEADER_SIZE - sizeof(headerTxt));

		context->fileOffset += success.getBytesProcessed();
	}
	else
	{
		const char buf[80] = {0};

		{
			system::IFile::success_t success;;
			context->writeContext.outputFile->write(success, name.c_str(), context->fileOffset, name.size());
	
			context->fileOffset += success.getBytesProcessed();
		}

		{
			system::IFile::success_t success;;
			context->writeContext.outputFile->write(success, buf, context->fileOffset, sizeleft);
	
			context->fileOffset += success.getBytesProcessed();
		}
	}

	uint32_t facenum = 0;
	for (auto& mb : mesh->getMeshBuffers())
		facenum += mb->getIndexCount()/3;
	{
		system::IFile::success_t success;;
		context->writeContext.outputFile->write(success, &facenum, context->fileOffset, sizeof(facenum));

		context->fileOffset += success.getBytesProcessed();
	}
	// write mesh buffers

	for (auto& buffer : mesh->getMeshBuffers())
	if (buffer)
	{
        asset::E_INDEX_TYPE type = buffer->getIndexType();
		if (!buffer->getIndexBufferBinding().buffer)
            type = asset::EIT_UNKNOWN;

		if (type== asset::EIT_16BIT)
            writeFacesBinary<uint16_t>(buffer, false, context->writeContext.outputFile, COLOR_ATTRIBUTE, &context->writeContext, &context->fileOffset);
		else if (type== asset::EIT_32BIT)
            writeFacesBinary<uint32_t>(buffer, false, context->writeContext.outputFile, COLOR_ATTRIBUTE, &context->writeContext, &context->fileOffset);
		else
            writeFacesBinary<uint16_t>(buffer, true, context->writeContext.outputFile, COLOR_ATTRIBUTE, &context->writeContext, &context->fileOffset); //template param doesn't matter if there's no indices
	}
	return true;
}

bool CSTLMeshWriter::writeMeshASCII(const asset::ICPUMesh* mesh, SContext* context)
{
	// write STL MESH header
    const char headerTxt[] = "Irrlicht-baw Engine ";

	{
		system::IFile::success_t success;;
		context->writeContext.outputFile->write(success, "solid ", context->fileOffset, 6);

		context->fileOffset += success.getBytesProcessed();
	}


	{
		system::IFile::success_t success;;
		context->writeContext.outputFile->write(success, headerTxt, context->fileOffset, sizeof(headerTxt) - 1);

		context->fileOffset += success.getBytesProcessed();
	}

	const std::string name = context->writeContext.outputFile->getFileName().filename().replace_extension().string();

	{
		system::IFile::success_t success;;
		context->writeContext.outputFile->write(success, name.c_str(), context->fileOffset, name.size());

		context->fileOffset += success.getBytesProcessed();
	}


	{
		system::IFile::success_t success;;
		context->writeContext.outputFile->write(success, "\n", context->fileOffset, 1);

		context->fileOffset += success.getBytesProcessed();
	}

	// write mesh buffers
	for (auto& buffer : mesh->getMeshBuffers())
	if (buffer)
	{
        asset::E_INDEX_TYPE type = buffer->getIndexType();
		if (!buffer->getIndexBufferBinding().buffer)
            type = asset::EIT_UNKNOWN;
		const uint32_t indexCount = buffer->getIndexCount();
		if (type==asset::EIT_16BIT)
		{
            //os::Printer::log("Writing mesh with 16bit indices");
            for (uint32_t j=0; j<indexCount; j+=3)
            {
                writeFaceText(
                    buffer->getPosition(((uint16_t*)buffer->getIndices())[j]),
                    buffer->getPosition(((uint16_t*)buffer->getIndices())[j+1]),
                    buffer->getPosition(((uint16_t*)buffer->getIndices())[j+2]),
					context
                );
            }
		}
		else if (type==asset::EIT_32BIT)
		{
            //os::Printer::log("Writing mesh with 32bit indices");
            for (uint32_t j=0; j<indexCount; j+=3)
            {
                writeFaceText(
                    buffer->getPosition(((uint32_t*)buffer->getIndices())[j]),
                    buffer->getPosition(((uint32_t*)buffer->getIndices())[j+1]),
                    buffer->getPosition(((uint32_t*)buffer->getIndices())[j+2]),
					context
                );
            }
		}
		else
        {
            //os::Printer::log("Writing mesh with no indices");
            for (uint32_t j=0; j<indexCount; j+=3)
            {
                writeFaceText(
                    buffer->getPosition(j),
                    buffer->getPosition(j+1ul),
                    buffer->getPosition(j+2ul),
					context
                );
            }
        }

		{
			system::IFile::success_t success;;
			context->writeContext.outputFile->write(success, "\n", context->fileOffset, 1);
	
			context->fileOffset += success.getBytesProcessed();
		}
	}

	{
		system::IFile::success_t success;;
		context->writeContext.outputFile->write(success, "endsolid ", context->fileOffset, 9);

		context->fileOffset += success.getBytesProcessed();
	}

	{
		system::IFile::success_t success;;
		context->writeContext.outputFile->write(success, headerTxt, context->fileOffset, sizeof(headerTxt) - 1);

		context->fileOffset += success.getBytesProcessed();
	}

	{
		system::IFile::success_t success;;
		context->writeContext.outputFile->write(success, name.c_str(), context->fileOffset, name.size());

		context->fileOffset += success.getBytesProcessed();
	}

	return true;
}

void CSTLMeshWriter::getVectorAsStringLine(const hlsl::float32_t4& v, std::string& s) const
{
    std::ostringstream tmp;
    tmp << v.x << " " << v.y << " " << v.z << "\n";
    s = std::string(tmp.str().c_str());
}

void CSTLMeshWriter::writeFaceText(
		const hlsl::float32_t4& v1,
		const hlsl::float32_t4& v2,
		const hlsl::float32_t4& v3,
		SContext* context)
{
	hlsl::float32_t3 vertex1 = hlsl::float32_t3(v3);
	hlsl::float32_t3 vertex2 = hlsl::float32_t3(v2);
	hlsl::float32_t3 vertex3 = hlsl::float32_t3(v1);
	hlsl::float32_t3 normal = hlsl::shapes::util::triangleNormal(vertex1, vertex2, vertex3);
	std::string tmp;

	auto flipVectors = [&]()
	{
		vertex1.x = -vertex1.x;
		vertex2.x = -vertex2.x;
		vertex3.x = -vertex3.x;
		normal = hlsl::shapes::util::triangleNormal(vertex1, vertex2, vertex3);
	};
	
	if (!(context->writeContext.params.flags & E_WRITER_FLAGS::EWF_MESH_IS_RIGHT_HANDED))
		flipVectors();
	
	{
		system::IFile::success_t success;;
		context->writeContext.outputFile->write(success, "facet normal ", context->fileOffset, 13);

		context->fileOffset += success.getBytesProcessed();
	}

	getVectorAsStringLine(hlsl::float32_t4(normal, 0), tmp);

	{
		system::IFile::success_t success;;
		context->writeContext.outputFile->write(success, tmp.c_str(), context->fileOffset, tmp.size());

		context->fileOffset += success.getBytesProcessed();
	}

	{
		system::IFile::success_t success;;
		context->writeContext.outputFile->write(success, "  outer loop\n", context->fileOffset, 13);

		context->fileOffset += success.getBytesProcessed();
	}

	{
		system::IFile::success_t success;;
		context->writeContext.outputFile->write(success, "    vertex ", context->fileOffset, 11);

		context->fileOffset += success.getBytesProcessed();
	}

	getVectorAsStringLine(hlsl::float32_t4(vertex1, 0), tmp);

	{
		system::IFile::success_t success;;
		context->writeContext.outputFile->write(success, tmp.c_str(), context->fileOffset, tmp.size());

		context->fileOffset += success.getBytesProcessed();
	}

	{
		system::IFile::success_t success;;
		context->writeContext.outputFile->write(success, "    vertex ", context->fileOffset, 11);

		context->fileOffset += success.getBytesProcessed();
	}

	getVectorAsStringLine(hlsl::float32_t4(vertex2, 0), tmp);

	{
		system::IFile::success_t success;;
		context->writeContext.outputFile->write(success, tmp.c_str(), context->fileOffset, tmp.size());

		context->fileOffset += success.getBytesProcessed();
	}

	{
		system::IFile::success_t success;;
		context->writeContext.outputFile->write(success, "    vertex ", context->fileOffset, 11);

		context->fileOffset += success.getBytesProcessed();
	}

	getVectorAsStringLine(hlsl::float32_t4(vertex3, 0), tmp);

	{
		system::IFile::success_t success;;
		context->writeContext.outputFile->write(success, tmp.c_str(), context->fileOffset, tmp.size());

		context->fileOffset += success.getBytesProcessed();
	}

	{
		system::IFile::success_t success;;
		context->writeContext.outputFile->write(success, "  endloop\n", context->fileOffset, 10);

		context->fileOffset += success.getBytesProcessed();
	}

	{
		system::IFile::success_t success;;
		context->writeContext.outputFile->write(success, "endfacet\n", context->fileOffset, 9);

		context->fileOffset += success.getBytesProcessed();
	}
}

#endif
