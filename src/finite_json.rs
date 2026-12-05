//! Validate the serialized data model before JSON can turn non-finite floats into null.
use serde::{Serialize, Serializer, ser};

struct Finite;

type Result<T = ()> = std::result::Result<T, serde_json::Error>;

pub(crate) fn to_string(value: &impl Serialize) -> Result<String> {
    value.serialize(Finite)?;
    serde_json::to_string(value)
}

macro_rules! accept_scalars {
    ($($method:ident($ty:ty)),* $(,)?) => {
        $(fn $method(self, _: $ty) -> Result { Ok(()) })*
    };
}

impl Serializer for Finite {
    type Ok = ();
    type Error = serde_json::Error;
    type SerializeSeq = Self;
    type SerializeTuple = Self;
    type SerializeTupleStruct = Self;
    type SerializeTupleVariant = Self;
    type SerializeMap = Self;
    type SerializeStruct = Self;
    type SerializeStructVariant = Self;

    accept_scalars!(
        serialize_bool(bool),
        serialize_i8(i8),
        serialize_i16(i16),
        serialize_i32(i32),
        serialize_i64(i64),
        serialize_i128(i128),
        serialize_u8(u8),
        serialize_u16(u16),
        serialize_u32(u32),
        serialize_u64(u64),
        serialize_u128(u128),
        serialize_char(char),
        serialize_str(&str),
        serialize_bytes(&[u8]),
    );

    fn serialize_f32(self, value: f32) -> Result {
        self.serialize_f64(f64::from(value))
    }
    fn serialize_f64(self, value: f64) -> Result {
        if value.is_finite() {
            Ok(())
        } else {
            Err(ser::Error::custom("self-model contains a non-finite float"))
        }
    }
    fn serialize_none(self) -> Result {
        Ok(())
    }
    fn serialize_some<T: ?Sized + Serialize>(self, value: &T) -> Result {
        value.serialize(self)
    }
    fn serialize_unit(self) -> Result {
        Ok(())
    }
    fn serialize_unit_struct(self, _: &'static str) -> Result {
        Ok(())
    }
    fn serialize_unit_variant(self, _: &'static str, _: u32, _: &'static str) -> Result {
        Ok(())
    }
    fn serialize_newtype_struct<T: ?Sized + Serialize>(self, _: &'static str, value: &T) -> Result {
        value.serialize(self)
    }
    fn serialize_newtype_variant<T: ?Sized + Serialize>(
        self,
        _: &'static str,
        _: u32,
        _: &'static str,
        value: &T,
    ) -> Result {
        value.serialize(self)
    }
    fn serialize_seq(self, _: Option<usize>) -> Result<Self> {
        Ok(self)
    }
    fn serialize_tuple(self, _: usize) -> Result<Self> {
        Ok(self)
    }
    fn serialize_tuple_struct(self, _: &'static str, _: usize) -> Result<Self> {
        Ok(self)
    }
    fn serialize_tuple_variant(
        self,
        _: &'static str,
        _: u32,
        _: &'static str,
        _: usize,
    ) -> Result<Self> {
        Ok(self)
    }
    fn serialize_map(self, _: Option<usize>) -> Result<Self> {
        Ok(self)
    }
    fn serialize_struct(self, _: &'static str, _: usize) -> Result<Self> {
        Ok(self)
    }
    fn serialize_struct_variant(
        self,
        _: &'static str,
        _: u32,
        _: &'static str,
        _: usize,
    ) -> Result<Self> {
        Ok(self)
    }
}

macro_rules! visit_compound {
    ($trait:ident, $($method:ident($($key:ident: $key_ty:ty)?)),+ $(,)?) => {
        impl ser::$trait for Finite {
            type Ok = ();
            type Error = serde_json::Error;
            $(fn $method<T: ?Sized + Serialize>(&mut self, $($key: $key_ty,)? value: &T) -> Result {
                value.serialize(Finite)
            })+
            fn end(self) -> Result { Ok(()) }
        }
    };
}

visit_compound!(SerializeSeq, serialize_element());
visit_compound!(SerializeTuple, serialize_element());
visit_compound!(SerializeTupleStruct, serialize_field());
visit_compound!(SerializeTupleVariant, serialize_field());
visit_compound!(SerializeMap, serialize_key(), serialize_value());
visit_compound!(SerializeStruct, serialize_field(_key: &'static str));
visit_compound!(SerializeStructVariant, serialize_field(_key: &'static str));

#[cfg(test)]
mod tests {
    #[test]
    fn rejects_nonfinite_values_nested_in_the_model() {
        let mut model = crate::core::SelfModel::default();
        assert!(super::to_string(&model).is_ok());
        model.thought_embedding = Some(vec![f32::INFINITY]);
        assert!(super::to_string(&model).is_err());
        model.thought_embedding = None;
        model.attention_patterns.insert("example".into(), f32::NAN);
        assert!(super::to_string(&model).is_err());
    }
}
